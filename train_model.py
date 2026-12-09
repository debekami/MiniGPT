import argparse
import json
import random
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from minigpt.autograd.xp import get_xp, set_gpu

# ==========================================
# KONFIGURACJA
# ==========================================
USE_GPU = True
# Ile kart graficznych trenuje naraz (Kaggle: GPU T4 x2 -> 2). Każda karta
# liczy własny batch BATCH_SIZE (w SFT: FINETUNE_BATCH_SIZE), więc krok
# optymalizatora widzi NUM_GPUS razy więcej przykładów. 1 = jedna karta.
NUM_GPUS = 2
# Defaults keep the helper functions usable after importing this module.
MODE = "new"
PROFILE_BATCHES = 0
GOLLEM_DATASET_ID = "SlayerLab/gollem-corpus-16b-pl"
GOLLEM_CONFIG = "default"
TRAIN_TOKENS = 100_000_000
VALIDATION_TOKENS = 500_000
TOKENIZER_CHARACTERS = 20_000_000  # na tylu znakach uczy się tokenizer
GOLLEM_MAX_DOCUMENT_CHARACTERS = 50_000
GOLLEM_SHUFFLE_BUFFER = 1_000
GOLLEM_SPLIT_SEED = 42
# Gotowe tokeny i tokenizer. W kolejnej sesji może wskazywać na /kaggle/input/...
DATA_PATH = "/kaggle/working/corpus"
CHECKPOINT_PATH = "/kaggle/working/checkpoints/MiniGPTv2"
FINETUNE_CHECKPOINT_PATH = "/kaggle/working/checkpoints/MiniGPTv2_SFT6"
# FINETUNE_DATASET_ID = "shefowl/polish-sft-synthetic"
# Plik z repozytorium; można też podać nazwę zbioru z Hugging Face.
FINETUNE_DATASET_ID = str(Path(__file__).resolve().parent / "sft_data" / "my_sft.jsonl")
FINETUNE_MAX_EXAMPLES = 5500
FINETUNE_MAX_TEXT_CHARACTERS = 1_500
FINETUNE_CONTEXT_LENGTH = 256
FINETUNE_BATCH_SIZE = 16
FINETUNE_EPOCHS = 3
FINETUNE_LEARNING_RATE = 2e-4  # szczyt; potem spada jak w pretrainingu
FINETUNE_MATH_EXAMPLES = 10_000  # działania z generatora; 0 wyłącza (z kalkulatorem więcej nie trzeba)
FINETUNE_CHAT_REPEATS = 2  # ile razy na epokę powtórzyć rozmowy (więcej = wkuwanie zdań)
# Sytuacje z sft_data/sytuacje/ (wiele sformułowań każdej); 0 wyłącza.
FINETUNE_INTENT_REPEATS = 3
# Działania w odpowiedziach liczy kalkulator (minigpt.tools.calculator);
# model uczy się go wywoływać. False = model liczy sam, jak dotąd.
FINETUNE_CALCULATOR = True
FINETUNE_KNOWLEDGE_REPEATS = 3  # ile razy na epokę powtórzyć wiedzę ogólną; 0 wyłącza
FINETUNE_MULTI_TURN = 6_000  # rozmowy z kilkoma wiadomościami
FINETUNE_PATIENCE = 2

VOCAB_SIZE = 4096  # razem z EOS
CONTEXT_LENGTH = 256
DATASET_STRIDE = 256  # równy kontekstowi: każdy token raz na epokę
BATCH_SIZE = 16
EPOCHS = 1
EARLY_STOPPING_PATIENCE = 3
LEARNING_RATE = 0.001
LOG_EVERY = 100  # co ile kroków wypisać loss i szybkość
SAVE_EVERY = 1_000  # co ile kroków zapisać checkpoint do wznowienia
EVAL_EVERY = 2_000  # co ile kroków walidacja i zapis najlepszego modelu
SHUFFLE_SEED = 42
MAX_GRAD_NORM = 1.0
WARMUP_STEPS = 500  # nie więcej niż 5% planu
MIN_LR_RATIO = 0.1  # LR na końcu planu = LEARNING_RATE * MIN_LR_RATIO

EMBEDDING_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 8

DROPOUT = 0.1

import numpy as np

from minigpt.autograd.tensor_optim import AdamW, warmup_cosine
from minigpt.data.chat_sft import key, multi_turn_rows, small_talk_rows, vary_prompt
from minigpt.data.corpus import (
    load_token_cache,  # noqa: F401 - re-exported
    prepare_corpus,
    save_token_cache,  # noqa: F401 - re-exported
    split_documents,
)
from minigpt.data.dataloader import DataLoader
from minigpt.data.dataset import TextDataset
from minigpt.data.intents_sft import intent_rows
from minigpt.data.knowledge_sft import knowledge_rows
from minigpt.data.math_sft import generate_math_rows, is_held_out
from minigpt.generation.generator import generate
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint, load_training_checkpoint
from minigpt.tools.calculator import annotate, complete_call
from minigpt.training.data_parallel import DataParallel
from minigpt.training.early_stopping import EarlyStopping
from minigpt.training.gpt_trainer import GPTTrainer


def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.3f} s"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours > 0:
        return f"{hours}h {minutes}m {secs:.1f}s"
    return f"{minutes}m {secs:.1f}s"

def check_num_gpus():
    global NUM_GPUS
    if isinstance(NUM_GPUS, bool) or not isinstance(NUM_GPUS, int) or NUM_GPUS < 1:
        raise ValueError("NUM_GPUS musi być liczbą całkowitą >= 1")
    if NUM_GPUS > 1 and not USE_GPU:
        print(f"USE_GPU = False: trening na CPU, NUM_GPUS = {NUM_GPUS} pominięte.")
        NUM_GPUS = 1


def training_batch_size(per_gpu):
    """Batch of one optimizer step: every GPU gets per_gpu examples."""
    return per_gpu * NUM_GPUS


def training_loader_on_gpu():
    """With several GPUs the batch is split on the CPU, so it stays in RAM."""
    return USE_GPU and NUM_GPUS == 1


def make_trainer(model, optimizer):
    if NUM_GPUS == 1:
        return GPTTrainer(model, optimizer, max_grad_norm=MAX_GRAD_NORM)
    with measure_time(f"kopie modelu na {NUM_GPUS} kartach"):
        parallel = DataParallel(model, NUM_GPUS)
    return GPTTrainer(
        model, optimizer, max_grad_norm=MAX_GRAD_NORM, data_parallel=parallel
    )


def describe_devices(per_gpu):
    if not USE_GPU:
        return "CPU"
    if NUM_GPUS == 1:
        return "1 GPU"
    return (
        f"{NUM_GPUS} GPU, batch {per_gpu} na kartę = "
        f"{training_batch_size(per_gpu)} na krok"
    )


def synchronize_device():
    xp = get_xp()
    if hasattr(xp, "cuda"):
        xp.cuda.get_current_stream().synchronize()

@contextmanager
def measure_time(label, sync_gpu=False):
    if sync_gpu:
        synchronize_device()
    started = time.perf_counter()
    try:
        yield
    finally:
        if sync_gpu:
            synchronize_device()
        print(f"Czas — {label}: {format_time(time.perf_counter() - started)}")

def open_gollem_documents():
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Brakuje pakietu datasets. Zainstaluj go poleceniem: "
            "python -m pip install -e \".[corpus]\""
        ) from error

    print(
        f"Pobieranie strumieniowe korpusu {GOLLEM_DATASET_ID} "
        f"(konfiguracja: {GOLLEM_CONFIG})..."
    )
    rows = load_dataset(
        GOLLEM_DATASET_ID,
        GOLLEM_CONFIG,
        split="train",
        streaming=True,
    ).shuffle(seed=GOLLEM_SPLIT_SEED, buffer_size=GOLLEM_SHUFFLE_BUFFER)
    return split_documents(rows, GOLLEM_SPLIT_SEED, GOLLEM_MAX_DOCUMENT_CHARACTERS)

def prepare_data(tokenizer=None):
    """Load or build the tokenized corpus, optionally for a given tokenizer."""
    return prepare_corpus(
        DATA_PATH,
        open_gollem_documents,
        settings={
            "dataset": GOLLEM_DATASET_ID,
            "config": GOLLEM_CONFIG,
            "split_seed": GOLLEM_SPLIT_SEED,
            "shuffle_buffer": GOLLEM_SHUFFLE_BUFFER,
            "max_document_characters": GOLLEM_MAX_DOCUMENT_CHARACTERS,
        },
        vocab_size=VOCAB_SIZE,
        train_tokens=TRAIN_TOKENS,
        val_tokens=VALIDATION_TOKENS,
        tokenizer_characters=TOKENIZER_CHARACTERS,
        tokenizer=tokenizer,
    )

def read_corpus_digest(path):
    metadata_path = Path(path) / "corpus.json"
    if not metadata_path.exists():
        return None
    try:
        with metadata_path.open(encoding="utf-8") as metadata_file:
            return json.load(metadata_file).get("digest")
    except (OSError, ValueError):
        return None

def save_corpus_digest(path, digest):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with (path / "corpus.json").open("w", encoding="utf-8") as metadata_file:
        json.dump({"digest": digest}, metadata_file)

def restore_training_progress(training_state, previous_digest, corpus_digest,
                              context_extended):
    """Return (best_val_loss, early_stopping_state, batch_in_epoch metadata).

    Progress is only comparable for the same corpus and the same context.
    """
    if previous_digest != corpus_digest or context_extended:
        return None, None, {}

    early_stopping_state = training_state.get("early_stopping")
    if early_stopping_state is not None:
        # Patience comes from this script. Running "continue" after an early
        # stop is an explicit decision to train on, so start counting again.
        early_stopping_state = {
            **early_stopping_state,
            "patience": EARLY_STOPPING_PATIENCE,
        }
        if early_stopping_state["should_stop"]:
            early_stopping_state.update(counter=0, should_stop=False)
    return training_state.get("best_val_loss"), early_stopping_state, training_state

def resolve_start_batch(progress, batches_per_epoch):
    batch = progress.get("batch_in_epoch", 0)
    if not batch:
        return 0
    if (
        progress.get("batches_per_epoch") != batches_per_epoch
        or progress.get("shuffle_seed") != SHUFFLE_SEED
        or not 0 < batch < batches_per_epoch
    ):
        print("Zmienił się podział na batche; przerwana epoka zacznie się od początku.")
        return 0
    return batch

def resolve_lr_plan(progress, optimizer_step, batches_per_epoch):
    """Return (plan, epochs): an unfinished saved plan or a new EPOCHS-long one.

    The plan keeps the cosine in one piece across interrupted sessions.
    """
    plan = progress.get("lr_plan")
    if plan is not None and plan["batches_per_epoch"] == batches_per_epoch:
        end = plan["start_step"] + plan["total_steps"]
        if plan["start_step"] <= optimizer_step < end:
            remaining = end - optimizer_step
            return plan, -(-remaining // batches_per_epoch)
    return {
        "start_step": optimizer_step,
        "total_steps": EPOCHS * batches_per_epoch,
        "batches_per_epoch": batches_per_epoch,
    }, EPOCHS

def make_lr_schedule(plan, peak=None):
    total_steps = plan["total_steps"]
    warmup_steps = min(WARMUP_STEPS, total_steps // 20)

    def schedule(optimizer_step):
        return warmup_cosine(
            optimizer_step - plan["start_step"],
            total_steps,
            LEARNING_RATE if peak is None else peak,
            warmup_steps,
            MIN_LR_RATIO,
        )

    return schedule

def clear_resume_checkpoint(path):
    path.mkdir(parents=True, exist_ok=True)
    for filename in (
        "config.json",
        "tokenizer.json",
        "weights.npz",
        "optimizer.json",
        "optimizer.npz",
        "training.json",
        "corpus.json",
    ):
        (path / filename).unlink(missing_ok=True)

def extend_model_context(model, context_length):
    if context_length <= model.context_length:
        return

    xp = get_xp()
    position_weights = model.embedding.position_embedding.weights
    old_weights = position_weights.data
    extra_weights = xp.random.normal(
        0.0,
        0.02,
        size=(context_length - model.context_length, model.embedding_dim),
    ).astype(old_weights.dtype)
    position_weights.data = xp.concatenate(
        (old_weights, extra_weights),
        axis=0,
    )
    position_weights.grad = xp.zeros(
        position_weights.data.shape,
        dtype=xp.float32,
    )
    model.context_length = context_length
    model.embedding.context_length = context_length

def load_sft_dataset():
    if not FINETUNE_DATASET_ID.endswith((".jsonl", ".json")):
        from datasets import load_dataset

        return load_dataset(FINETUNE_DATASET_ID, split="train")
    path = Path(FINETUNE_DATASET_ID)
    if not path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono danych SFT: {path}. Plik my_sft.jsonl powinien "
            "leżeć w sft_data/ repozytorium; albo popraw FINETUNE_DATASET_ID."
        )
    with path.open(encoding="utf-8-sig") as sft_file:
        return [json.loads(line) for line in sft_file if line.strip()]

def is_held_out_row(row):
    """Calculations reserved for evaluation must not be trained on."""
    match = re.search(r"(\d+) ?([+-]) ?(\d+)", row["prompt"])
    return bool(match) and is_held_out(match[2], int(match[1]), int(match[3]))

def mix_sft_rows(chat_rows):
    """Return (training, chat validation, arithmetic validation) rows."""
    # All spellings of one prompt go to the same side. Everyday messages are
    # too important to be held out.
    from minigpt import evaluation

    small_talk = small_talk_rows()
    evaluation_rows = evaluation.load_questions(evaluation.DEFAULT_QUESTIONS)
    knowledge, knowledge_validation = [], []
    if FINETUNE_KNOWLEDGE_REPEATS:
        knowledge, knowledge_validation = knowledge_rows(excluded=[
            row["prompt"] for row in evaluation_rows + small_talk
        ])
    intents, intent_validation = [], []
    if FINETUNE_INTENT_REPEATS:
        # Already repeated: every message once as written, then as typed.
        intents, intent_validation = intent_rows(
            excluded=[
                row["prompt"] for row in
                evaluation_rows + small_talk + knowledge + knowledge_validation
            ],
            repeats=FINETUNE_INTENT_REPEATS,
        )
    # A question taught here must not get another answer from my_sft.jsonl.
    essential = {
        key(row["prompt"]) for row in
        small_talk + knowledge + knowledge_validation + intents + intent_validation
    }
    prompts = sorted({key(row["prompt"]) for row in chat_rows} - essential)
    np.random.default_rng(42).shuffle(prompts)
    validation_prompts = set(prompts[:max(1, len(prompts) // 10)])
    rng = random.Random(42)
    single, training, chat_validation, math_validation = list(small_talk), [], [], []
    asked = {key(row["prompt"]) for row in evaluation_rows}
    for row in chat_rows:
        prompt = key(row["prompt"])
        if prompt in asked:
            continue  # an evaluation question must stay unseen
        if prompt in validation_prompts:
            chat_validation.append(row)
        elif prompt not in essential and not is_held_out_row(row):
            single.append(row)
    for row in single:
        # Once as it is, then the way people really type.
        training.append(row)
        for _ in range(FINETUNE_CHAT_REPEATS - 1):
            training.append({**row, "prompt": vary_prompt(row["prompt"], rng)})
    for row in knowledge:
        training.append(row)
        for _ in range(FINETUNE_KNOWLEDGE_REPEATS - 1):
            training.append({**row, "prompt": vary_prompt(row["prompt"], rng)})
    training += intents
    chat_validation += knowledge_validation + intent_validation
    history = list(training)
    if FINETUNE_MATH_EXAMPLES:
        math_rows = generate_math_rows(FINETUNE_MATH_EXAMPLES, seed=42)
        training += math_rows
        math_validation = generate_math_rows(800, seed=43, held_out=True)
        # Tables are never held out; they would only raise the score.
        math_validation = [r for r in math_validation if not re.search(r"[*/]", r["answer"])]
        history += math_rows[:2_000]
    if FINETUNE_MULTI_TURN:
        # Small talk is what people mix into a conversation.
        training += multi_turn_rows(
            history + small_talk * 6, FINETUNE_MULTI_TURN, seed=44
        )
    if FINETUNE_CALCULATOR:
        # Only answers get calls: a history in a prompt shows what the user
        # saw, and calls are hidden from the user.
        training, chat_validation, math_validation = (
            [{**row, "answer": annotate(row["answer"])} for row in rows]
            for rows in (training, chat_validation, math_validation)
        )
    return training, chat_validation, math_validation


def answer_accuracy(model, loader):
    """Return (token accuracy, share of answers right from start to end)."""
    from minigpt.autograd.grad_mode import no_grad

    tokens = right_tokens = answers = right_answers = 0
    model.set_training(False)
    with no_grad():
        for inputs, targets, mask in loader:
            right = model(inputs).data.argmax(axis=-1) == targets
            active = mask > 0
            tokens += int(active.sum())
            right_tokens += int((right & active).sum())
            answers += len(inputs)
            right_answers += int((right | ~active).all(axis=1).sum())
    return right_tokens / tokens, right_answers / answers

def run_finetune():
    run_started = time.perf_counter()

    if not Path(CHECKPOINT_PATH, "config.json").exists():
        raise FileNotFoundError(
            f"Nie znaleziono modelu bazowego: {CHECKPOINT_PATH}"
        )

    print(f"Pobieranie zbioru {FINETUNE_DATASET_ID}...")
    with measure_time("pobranie lub odczyt zbioru SFT z cache"):
        dataset = load_sft_dataset()
    with measure_time("odczyt i wstępne filtrowanie przykładów SFT"):
        rows = []
        rejected_format = 0
        rejected_chars = 0
        for row in dataset:
            messages = row.get("messages")
            if isinstance(messages, list):
                user_message = next(
                    (
                        message.get("content", "")
                        for message in messages
                        if message.get("role") == "user"
                    ),
                    "",
                )
                assistant_message = next(
                    (
                        message.get("content", "")
                        for message in messages
                        if message.get("role") == "assistant"
                    ),
                    "",
                )
            else:
                user_message = row.get("prompt", "")
                assistant_message = row.get("answer", "")

            prompt = str(user_message or "").strip()
            answer = str(assistant_message or "").strip()
            if not prompt or not answer:
                rejected_format += 1
                continue
            if len(prompt) + len(answer) > FINETUNE_MAX_TEXT_CHARACTERS:
                rejected_chars += 1
                continue
            rows.append({"prompt": prompt, "answer": answer})

        if len(rows) > FINETUNE_MAX_EXAMPLES:
            rng = np.random.default_rng(42)
            selected = rng.choice(
                len(rows),
                size=FINETUNE_MAX_EXAMPLES,
                replace=False,
            )
            rows = [rows[int(index)] for index in selected]

    print(
        f"Przykłady po filtrze formatu i długości: {len(rows):,}; "
        f"odrzucone — format: {rejected_format:,}, "
        f"limit znaków: {rejected_chars:,}"
    )
    if len(rows) < 2:
        raise ValueError("Zbiór musi zawierać co najmniej dwa przykłady")

    with measure_time("podział przykładów SFT na train/val"):
        training_rows, chat_rows, math_rows = mix_sft_rows(rows)

    with measure_time("wczytanie bazowego checkpointu"):
        model, tokenizer = load_checkpoint(CHECKPOINT_PATH)
    with measure_time("rozszerzenie kontekstu modelu"):
        extend_model_context(model, FINETUNE_CONTEXT_LENGTH)
    if getattr(tokenizer, "split_chunks", False):
        tokenizer.use_single_digits()

    from minigpt.data.instruction_dataset import (
        InstructionDataLoader,
        InstructionDataset,
    )

    with measure_time("tokenizacja i przygotowanie przykładów SFT"):
        training_dataset = InstructionDataset(
            training_rows,
            tokenizer,
            model.context_length,
        )
        validation_dataset = InstructionDataset(
            chat_rows + math_rows,
            tokenizer,
            model.context_length,
        )
        # Scored apart: one mixed loss once picked the epoch that could not count.
        score_loaders = [
            InstructionDataLoader(
                InstructionDataset(part, tokenizer, model.context_length),
                FINETUNE_BATCH_SIZE, shuffle=False, use_gpu=USE_GPU,
            )
            for part in (chat_rows, math_rows)
        ]
    if not training_dataset or not validation_dataset:
        raise ValueError("Nie udało się przygotować przykładów SFT")

    resume_checkpoint_path = Path(FINETUNE_CHECKPOINT_PATH) / "resume"
    if Path(FINETUNE_CHECKPOINT_PATH).exists():
        print(
            f"UWAGA: Checkpoint {FINETUNE_CHECKPOINT_PATH} "
            "zostanie nadpisany."
        )
    clear_resume_checkpoint(resume_checkpoint_path)

    with measure_time("utworzenie DataLoaderów i optymalizatora SFT"):
        training_loader = InstructionDataLoader(
            training_dataset,
            training_batch_size(FINETUNE_BATCH_SIZE),
            shuffle=True,
            use_gpu=training_loader_on_gpu(),
        )
        validation_loader = InstructionDataLoader(
            validation_dataset,
            FINETUNE_BATCH_SIZE,
            shuffle=False,
            use_gpu=USE_GPU,
        )
        optimizer = AdamW(
            model.parameters(),
            learning_rate=FINETUNE_LEARNING_RATE,
            decay_mask=model.weight_decay_mask(),
        )

    print(f"Przykłady train/val: {len(training_dataset)} / {len(validation_dataset)}")
    print(f"Kontekst: {model.context_length} tokenów")
    print(
        f"Odrzucone przez limit tokenów — prompty: "
        f"{training_dataset.dropped_prompts + validation_dataset.dropped_prompts}, "
        f"odpowiedzi: "
        f"{training_dataset.dropped_answers + validation_dataset.dropped_answers}"
    )

    def epoch_score():
        chat = answer_accuracy(model, score_loaders[0])[0]
        if not len(score_loaders[1]):
            return chat, f"Ocena epoki | rozmowy: {chat:.1%} tokenów"
        math = answer_accuracy(model, score_loaders[1])[1]
        return (chat + math) / 2, (
            f"Ocena epoki | rozmowy: {chat:.1%} tokenów | "
            f"nowe działania: {math:.1%} dobrze"
        )

    print(f"Urządzenia: {describe_devices(FINETUNE_BATCH_SIZE)}")
    trainer = make_trainer(model, optimizer)
    with measure_time("trening SFT wraz z walidacją i checkpointami", sync_gpu=True):
        history = trainer.fit(
            training_loader,
            epochs=FINETUNE_EPOCHS,
            validation_loader=validation_loader,
            early_stopping=EarlyStopping(patience=FINETUNE_PATIENCE),
            checkpoint_path=FINETUNE_CHECKPOINT_PATH,
            tokenizer=tokenizer,
            profile_batches=PROFILE_BATCHES,
            resume_checkpoint_path=str(resume_checkpoint_path),
            log_every=LOG_EVERY,
            lr_schedule=make_lr_schedule(
                {
                    "start_step": 0,
                    "total_steps": FINETUNE_EPOCHS * len(training_loader),
                },
                peak=FINETUNE_LEARNING_RATE,
            ),
            epoch_score=epoch_score,
        )

    print(f"Najlepsza epoka: {history.get('best_epoch')}")

    with measure_time("wczytanie najlepszego checkpointu SFT"):
        model, tokenizer = load_checkpoint(FINETUNE_CHECKPOINT_PATH)
    print("\nPrzykładowe odpowiedzi:")
    for question in (
        "siema", "czesc", "Kim jesteś?", "w jajcu", "?", "Gdzie leży Polska?", "2+2", "Ile to 12 + 7?", "Ile to 6 * 8?",
    ):
        prompt = f"<|user|>: {question}\n<|assistant|>:"
        answer = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=64,
            repetition_penalty=1.3,
            # Shown with the calls, to see whether the model uses the calculator.
            tool=complete_call if FINETUNE_CALCULATOR else None,
        )[len(prompt):]
        print(f"  {question} -> {answer.strip()}")
    from minigpt import evaluation

    evaluation.main([
        "--checkpoint", FINETUNE_CHECKPOINT_PATH,
        "--device", "gpu" if USE_GPU else "cpu",
    ])
    print(f"Czas całego fine-tuningu: {format_time(time.perf_counter() - run_started)}")

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("prepare", "new", "continue", "finetune"),
        default="new"
    )
    parser.add_argument(
        "--profile-batches",
        type=int,
        default=0,
        help="Profile batch preparation and train_step for the first N batches"
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="Number of GPUs to train on (overrides NUM_GPUS)",
    )
    return parser


def main(argv=None):
    global MODE, PROFILE_BATCHES, NUM_GPUS

    args = build_parser().parse_args(argv)
    MODE = args.mode
    PROFILE_BATCHES = args.profile_batches
    if args.gpus is not None:
        NUM_GPUS = args.gpus

    if MODE == "prepare":
        # Data only: needs no GPU, so it can run in a CPU session.
        with measure_time("przygotowanie korpusu"):
            prepare_data()
        return

    check_num_gpus()
    set_gpu(USE_GPU)

    run_started = time.perf_counter()
    if PROFILE_BATCHES < 0:
        print("--profile-batches musi być >= 0")
        sys.exit(1)

    if MODE == "finetune":
        run_finetune()
        return

    print(f"Tryb: {MODE}")
    print(f"Urządzenie: {describe_devices(BATCH_SIZE)} ({get_xp().__name__})")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    resume_checkpoint_path = Path(CHECKPOINT_PATH) / "resume"
    best_val_loss = None
    early_stopping_state = None
    progress = {}
    context_extended = False

    if MODE == "new":
        # Before touching any checkpoint, so a failure here loses nothing.
        with measure_time("przygotowanie korpusu"):
            corpus = prepare_data()
        tokenizer = corpus.tokenizer
        if Path(CHECKPOINT_PATH).exists():
            print(f"UWAGA: Checkpoint {CHECKPOINT_PATH} już istnieje. Zostanie nadpisany.")
        clear_resume_checkpoint(resume_checkpoint_path)
        
        with measure_time("inicjalizacja modelu i optymalizatora"):
            model = GPT(
                vocab_size=tokenizer.vocab_size,
                context_length=CONTEXT_LENGTH,
                embedding_dim=EMBEDDING_DIM,
                num_heads=NUM_HEADS,
                num_layers=NUM_LAYERS,
                dropout=DROPOUT
            )
            optimizer = AdamW(model.parameters(), learning_rate=LEARNING_RATE)
        start_epoch = 0
        
    else:
        if not Path(CHECKPOINT_PATH).exists():
            print(f"BŁĄD: Nie znaleziono checkpointu {CHECKPOINT_PATH}.")
            print("Użyj 'new', aby najpierw wytrenować model.")
            sys.exit(1)

        print("Wczytywanie checkpointu...")
        resume_files = ("config.json", "tokenizer.json", "weights.npz")
        has_resume_checkpoint = all(
            (resume_checkpoint_path / filename).exists()
            for filename in resume_files
        )
        resume_source = (
            resume_checkpoint_path
            if has_resume_checkpoint
            else Path(CHECKPOINT_PATH)
        )
        with measure_time("wczytanie checkpointu i optymalizatora"):
            model, tokenizer, optimizer, start_epoch, training_state = (
                load_training_checkpoint(
                    resume_source,
                    learning_rate=LEARNING_RATE,
                    return_metadata=True,
                )
            )
        with measure_time("przygotowanie korpusu"):
            corpus = prepare_data(tokenizer)
        # The checkpoint stores the scheduled value; the config sets the peak.
        optimizer.learning_rate = LEARNING_RATE
        if training_state["optimizer_restored"]:
            print(f"Wczytano stan optymalizatora z: {resume_source}")
        else:
            print(
                "Checkpoint zawiera wagi i tokenizer, ale nie stan AdamW. "
                "Trening ruszy od tych wag z nowym stanem optymalizatora."
            )
        if model.context_length < CONTEXT_LENGTH:
            previous_context = model.context_length
            extend_model_context(model, CONTEXT_LENGTH)
            optimizer = AdamW(model.parameters(), learning_rate=LEARNING_RATE)
            context_extended = True
            print(
                f"Rozszerzono kontekst modelu: {previous_context} -> "
                f"{model.context_length}. Stan optymalizatora zresetowano."
            )
        elif model.context_length > CONTEXT_LENGTH:
            print(
                f"Checkpoint ma kontekst {model.context_length}, większy niż "
                f"CONTEXT_LENGTH={CONTEXT_LENGTH}; pozostawiam kontekst checkpointu."
            )
        previous_corpus_digest = (
            training_state.get("corpus_digest")
            or read_corpus_digest(resume_source)
        )
        best_val_loss, early_stopping_state, progress = restore_training_progress(
            training_state,
            previous_corpus_digest,
            corpus.digest,
            context_extended,
        )
        if previous_corpus_digest != corpus.digest or context_extended:
            if previous_corpus_digest != corpus.digest:
                print(
                    "Wykryto inny korpus niż w poprzednim treningu. "
                    "Zachowuję wagi i stan optymalizatora, ale zaczynam "
                    "porównywanie walidacji od nowa."
                )
            elif context_extended:
                print(
                    "Kontekst modelu się zmienił; porównywanie walidacji "
                    "zacznie się od nowa."
                )

    train_tokens, val_tokens = corpus.train_tokens, corpus.val_tokens
    if DATASET_STRIDE > model.context_length:
        raise ValueError(
            f"DATASET_STRIDE ({DATASET_STRIDE}) nie może być większy od "
            f"kontekstu modelu ({model.context_length}); część tokenów byłaby pomijana."
        )

    with measure_time("utworzenie okien i DataLoaderów"):
        train_dataset = TextDataset(
            train_tokens,
            model.context_length,
            stride=DATASET_STRIDE,
        )
        val_dataset = TextDataset(
            val_tokens,
            model.context_length,
            stride=DATASET_STRIDE,
        )

        train_loader = DataLoader(
            train_dataset,
            training_batch_size(BATCH_SIZE),
            shuffle=True,
            use_gpu=training_loader_on_gpu(),
        )
        val_loader = DataLoader(
            val_dataset,
            BATCH_SIZE,
            shuffle=False,
            use_gpu=USE_GPU,
        )

    print(f"Parametry modelu: {sum(p.data.size for p in model.parameters()):,}")
    print(f"Tokeny (train/val): {len(train_tokens):,} / {len(val_tokens):,}")
    start_batch = resolve_start_batch(progress, len(train_loader))
    if start_batch == 0 and progress.get("batch_in_epoch"):
        # The interrupted epoch restarts, so its old plan no longer lines up.
        progress = {}
    lr_plan, epochs = resolve_lr_plan(progress, optimizer.t, len(train_loader))
    plan_done = optimizer.t - lr_plan["start_step"]
    print(
        f"Plan LR: szczyt {LEARNING_RATE:g}, koniec {LEARNING_RATE * MIN_LR_RATIO:g}, "
        f"krok {plan_done:,}/{lr_plan['total_steps']:,}"
    )
    if plan_done:
        print(f"Dokańczam przerwany plan: epok do przejścia {epochs} (EPOCHS pominięte)")
    print(
        f"Start od epoki: {start_epoch + 1}, "
        f"krok {start_batch + 1}/{len(train_loader)}"
    )

    optimizer.set_decay_mask(model.weight_decay_mask())
    trainer = make_trainer(model, optimizer)
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE)

    print("\nRozpoczynam trening...\n")
    with measure_time("trening modelu wraz z walidacją i checkpointami", sync_gpu=True):
        history = trainer.fit(
            train_loader,
            epochs=epochs,
            validation_loader=val_loader,
            early_stopping=early_stopping,
            checkpoint_path=CHECKPOINT_PATH,
            tokenizer=tokenizer,
            profile_batches=PROFILE_BATCHES,
            resume_checkpoint_path=str(resume_checkpoint_path),
            start_epoch=start_epoch,
            best_val_loss=best_val_loss,
            early_stopping_state=early_stopping_state,
            log_every=LOG_EVERY,
            save_every=SAVE_EVERY,
            eval_every=EVAL_EVERY,
            start_batch=start_batch,
            shuffle_seed=SHUFFLE_SEED,
            checkpoint_metadata={
                "corpus_digest": corpus.digest,
                "lr_plan": lr_plan,
            },
            lr_schedule=make_lr_schedule(lr_plan),
        )
    save_corpus_digest(CHECKPOINT_PATH, corpus.digest)
    save_corpus_digest(resume_checkpoint_path, corpus.digest)

    print()
    print(f"Najlepsza epoka: {history.get('best_epoch')}")
    print(f"Najlepszy val loss: {history.get('best_val_loss')}")

    # Wczytaj najlepszy checkpoint do generacji
    with measure_time("wczytanie najlepszego checkpointu"):
        model, tokenizer = load_checkpoint(CHECKPOINT_PATH)
    
    print("\nGeneracja tekstu:\n")
    prompt = tokenizer.decode(train_tokens[:8].tolist())
    for temp in [0.5, 1.0]:
        with measure_time(f"generacja, temperatura {temp}", sync_gpu=True):
            result = generate(
                model, tokenizer, prompt,
                max_new_tokens=100,
                temperature=temp,
                top_k=10
            )
        print(f"--- Temperature: {temp} ---")
        print(result.strip())
        print()
    print(f"Czas całego przebiegu: {format_time(time.perf_counter() - run_started)}")

if __name__ == "__main__":
    main()
