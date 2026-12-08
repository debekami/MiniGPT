import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from minigpt.autograd.xp import get_xp, set_gpu

# ==========================================
# KONFIGURACJA
# ==========================================
USE_GPU = True
# Defaults keep the helper functions usable after importing this module.
MODE = "new"
PROFILE_BATCHES = 0
GOLLEM_DATASET_ID = "SlayerLab/gollem-corpus-16b-pl"
GOLLEM_CONFIG = "default"
GOLLEM_MAX_TRAIN_CHARACTERS = 50_000_000
GOLLEM_MAX_VALIDATION_CHARACTERS = 5_000_000
GOLLEM_MAX_DOCUMENT_CHARACTERS = 50_000
GOLLEM_SHUFFLE_BUFFER = 1_000
GOLLEM_SPLIT_SEED = 42
CHECKPOINT_PATH = "/kaggle/working/checkpoints/minigptv1/MiniGPTv1"
FINETUNE_CHECKPOINT_PATH = "/kaggle/working/checkpoints/MiniGPTv1_SFT"
# FINETUNE_DATASET_ID = "shefowl/polish-sft-synthetic"
FINETUNE_DATASET_ID = "/kaggle/working/my_sft.jsonl"
FINETUNE_MAX_EXAMPLES = 5500
FINETUNE_MAX_TEXT_CHARACTERS = 1_500
FINETUNE_CONTEXT_LENGTH = 256
FINETUNE_BATCH_SIZE = 4
FINETUNE_EPOCHS = 5
FINETUNE_LEARNING_RATE = 1e-5
FINETUNE_PATIENCE = 2

VOCAB_SIZE = 1024
CONTEXT_LENGTH = 256
DATASET_STRIDE = 128
BATCH_SIZE = 16
EPOCHS = 3
EARLY_STOPPING_PATIENCE = 3
LEARNING_RATE = 0.001
LOG_EVERY = 100  # co ile kroków wypisać loss i szybkość
SAVE_EVERY = 1_000  # co ile kroków zapisać checkpoint do wznowienia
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
from minigpt.data.dataloader import DataLoader
from minigpt.data.dataset import TextDataset
from minigpt.generation.generator import generate
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint, load_training_checkpoint
from minigpt.tokenizer.bpe import BPETokenizer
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

def prepare_data():
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Brakuje pakietu datasets. Zainstaluj go poleceniem: "
            ".venv\\Scripts\\python.exe -m pip install -e \".[corpus]\""
        ) from error

    print(
        f"Pobieranie strumieniowe korpusu {GOLLEM_DATASET_ID} "
        f"(konfiguracja: {GOLLEM_CONFIG})..."
    )
    with measure_time("pobranie lub odczyt GoLLeM z cache"):
        dataset = load_dataset(
            GOLLEM_DATASET_ID,
            GOLLEM_CONFIG,
            split="train",
            streaming=True,
        ).shuffle(seed=GOLLEM_SPLIT_SEED, buffer_size=GOLLEM_SHUFFLE_BUFFER)

    train_parts = []
    val_parts = []
    train_characters = 0
    val_characters = 0
    train_documents = 0
    val_documents = 0

    with measure_time("odczyt próbki i podział dokumentów GoLLeM"):
        for index, row in enumerate(dataset):
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            text = text[:GOLLEM_MAX_DOCUMENT_CHARACTERS]
            document_id = str(row.get("document_id") or index)
            digest = hashlib.sha256(
                f"{GOLLEM_SPLIT_SEED}:{document_id}".encode("utf-8")
            ).digest()
            is_validation = int.from_bytes(digest[:8], "big") % 10 == 0

            if is_validation:
                remaining = GOLLEM_MAX_VALIDATION_CHARACTERS - val_characters
                if remaining <= 0:
                    continue
                text = text[:remaining]
                val_parts.append(text)
                val_characters += len(text)
                val_documents += 1
            else:
                remaining = GOLLEM_MAX_TRAIN_CHARACTERS - train_characters
                if remaining <= 0:
                    continue
                text = text[:remaining]
                train_parts.append(text)
                train_characters += len(text)
                train_documents += 1

            if (
                train_characters >= GOLLEM_MAX_TRAIN_CHARACTERS
                and val_characters >= GOLLEM_MAX_VALIDATION_CHARACTERS
            ):
                break

    if not train_parts or not val_parts:
        raise ValueError(
            "Nie udało się zebrać tekstu GoLLeM dla train i validation."
        )

    print(
        f"GoLLeM ({GOLLEM_CONFIG}) train/val: "
        f"{train_documents:,} / {val_documents:,} dokumentów, "
        f"{train_characters:,} / {val_characters:,} znaków"
    )
    return "\n\n".join(train_parts), "\n\n".join(val_parts)

def get_corpus_digest(train_text, val_text):
    return hashlib.sha256(
        (train_text + "\0" + val_text).encode("utf-8")
    ).hexdigest()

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

def make_lr_schedule(plan):
    total_steps = plan["total_steps"]
    warmup_steps = min(WARMUP_STEPS, total_steps // 20)

    def schedule(optimizer_step):
        return warmup_cosine(
            optimizer_step - plan["start_step"],
            total_steps,
            LEARNING_RATE,
            warmup_steps,
            MIN_LR_RATIO,
        )

    return schedule

def get_token_cache_path(train_text, val_text, tokenizer):
    corpus_digest = get_corpus_digest(train_text, val_text)
    tokenizer_data = json.dumps(
        tokenizer.save(),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    tokenizer_digest = hashlib.sha256(tokenizer_data).hexdigest()
    cache_dir = Path("datasets/.token_cache_gollem")
    return cache_dir / f"tokens_{corpus_digest}_{tokenizer_digest}.bin"

_TOKEN_CACHE_HEADER = struct.Struct("<8sQQ")
_TOKEN_CACHE_MAGIC = b"MGPTTOK1"

def _validated_uint16_tokens(tokens, vocab_size):
    values = np.asarray(tokens)
    if values.ndim == 1 and values.size == 0:
        return np.empty(0, dtype=np.uint16)
    if values.ndim != 1 or values.dtype.kind not in "ui":
        raise ValueError("Token cache input must be a one-dimensional integer array")
    if values.size and (int(values.min()) < 0 or int(values.max()) >= vocab_size):
        raise ValueError("Token id is outside the tokenizer vocabulary")
    if values.size and int(values.max()) > np.iinfo(np.uint16).max:
        raise ValueError("Token id does not fit in uint16")
    return values.astype(np.uint16, copy=False)

def save_token_cache(path, train_tokens, val_tokens, vocab_size=65536):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    train = _validated_uint16_tokens(train_tokens, vocab_size)
    validation = _validated_uint16_tokens(val_tokens, vocab_size)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as cache_file:
            cache_file.write(_TOKEN_CACHE_HEADER.pack(
                _TOKEN_CACHE_MAGIC, len(train), len(validation)
            ))
            train.tofile(cache_file)
            validation.tofile(cache_file)
            cache_file.flush()
            os.fsync(cache_file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise

def load_token_cache(path, vocab_size):
    path = Path(path)
    with path.open("rb") as cache_file:
        header = cache_file.read(_TOKEN_CACHE_HEADER.size)
    if len(header) != _TOKEN_CACHE_HEADER.size:
        raise ValueError("Truncated token cache header")
    magic, train_length, validation_length = _TOKEN_CACHE_HEADER.unpack(header)
    if magic != _TOKEN_CACHE_MAGIC:
        raise ValueError("Unknown token cache format")
    total = train_length + validation_length
    expected_size = _TOKEN_CACHE_HEADER.size + total * np.dtype(np.uint16).itemsize
    if path.stat().st_size != expected_size:
        raise ValueError("Token cache length does not match its header")
    if total == 0:
        tokens = np.empty(0, dtype=np.uint16)
    else:
        tokens = np.memmap(
            path, dtype=np.uint16, mode="r", offset=_TOKEN_CACHE_HEADER.size,
            shape=(total,),
        )
        if int(tokens.max()) >= vocab_size:
            tokens._mmap.close()
            raise ValueError("Cached token id is outside the tokenizer vocabulary")
    split = int(train_length)
    return tokens[:split], tokens[split:]

def load_or_encode_tokens(train_text, val_text, tokenizer):
    with measure_time("obliczenie identyfikatora cache"):
        cache_path = get_token_cache_path(train_text, val_text, tokenizer)
    if cache_path.exists():
        try:
            with measure_time("odczyt tokenów z cache"):
                train_tokens, val_tokens = load_token_cache(
                    cache_path, tokenizer.vocab_size
                )
            print(f"Wczytano zakodowany korpus z cache: {cache_path}")
            return train_tokens, val_tokens
        except (OSError, ValueError, IndexError, struct.error):
            cache_path.unlink(missing_ok=True)

    print("Kodowanie korpusu tokenizerem...")
    with measure_time("kodowanie części treningowej tokenizerem"):
        train_tokens = tokenizer.encode(train_text)
    with measure_time("kodowanie części walidacyjnej tokenizerem"):
        val_tokens = tokenizer.encode(val_text)
    with measure_time("zapis tokenów do cache"):
        save_token_cache(cache_path, train_tokens, val_tokens, tokenizer.vocab_size)
    with measure_time("odczyt tokenów z nowego cache"):
        train_tokens, val_tokens = load_token_cache(cache_path, tokenizer.vocab_size)
    return train_tokens, val_tokens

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

def run_finetune():
    run_started = time.perf_counter()
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Brakuje pakietu datasets. Zainstaluj go poleceniem: "
                ".venv\\Scripts\\python.exe -m pip install -e \".[corpus]\""
        ) from error

    if not Path(CHECKPOINT_PATH, "config.json").exists():
        raise FileNotFoundError(
            f"Nie znaleziono modelu bazowego: {CHECKPOINT_PATH}"
        )

    print(f"Pobieranie zbioru {FINETUNE_DATASET_ID}...")
    with measure_time("pobranie lub odczyt zbioru SFT z cache"):
        # dataset = load_dataset(FINETUNE_DATASET_ID, split="train")
        dataset = load_dataset(
            "json",
            data_files=FINETUNE_DATASET_ID,
            split="train"
        )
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
        indices = np.arange(len(rows))
        np.random.default_rng(42).shuffle(indices)
        validation_size = max(1, int(len(indices) * 0.1))
        validation_rows = [
            rows[int(index)] for index in indices[:validation_size]
        ]
        training_rows = [
            rows[int(index)] for index in indices[validation_size:]
        ]

    with measure_time("wczytanie bazowego checkpointu"):
        model, tokenizer = load_checkpoint(CHECKPOINT_PATH)
    with measure_time("rozszerzenie kontekstu modelu"):
        extend_model_context(model, FINETUNE_CONTEXT_LENGTH)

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
            validation_rows,
            tokenizer,
            model.context_length,
        )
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
            FINETUNE_BATCH_SIZE,
            shuffle=True,
            use_gpu=USE_GPU,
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

    trainer = GPTTrainer(model, optimizer, max_grad_norm=MAX_GRAD_NORM)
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
        )

    print(f"Najlepsza epoka: {history.get('best_epoch')}")
    print(f"Najlepszy val loss: {history.get('best_val_loss')}")

    with measure_time("wczytanie najlepszego checkpointu SFT"):
        model, tokenizer = load_checkpoint(FINETUNE_CHECKPOINT_PATH)
    prompt = "<|user|>: Cześć. Przedstaw się krótko.\n<|assistant|>:"
    print("\nPrzykładowa odpowiedź:\n")
    with measure_time("przykładowa generacja", sync_gpu=True):
        result = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=64,
            temperature=0.7,
            top_k=10,
        )
    print(result)
    print(f"Czas całego fine-tuningu: {format_time(time.perf_counter() - run_started)}")

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("new", "continue", "finetune"),
        default="new"
    )
    parser.add_argument(
        "--profile-batches",
        type=int,
        default=0,
        help="Profile batch preparation and train_step for the first N batches"
    )
    return parser


def main(argv=None):
    global MODE, PROFILE_BATCHES

    args = build_parser().parse_args(argv)
    MODE = args.mode
    PROFILE_BATCHES = args.profile_batches
    set_gpu(USE_GPU)

    run_started = time.perf_counter()
    if MODE not in ("new", "continue", "finetune"):
        print("Użycie: python train_model.py [new|continue|finetune]")
        sys.exit(1)
    if PROFILE_BATCHES < 0:
        print("--profile-batches musi być >= 0")
        sys.exit(1)

    if MODE == "finetune":
        run_finetune()
        return

    print(f"Tryb: {MODE}")
    print(f"Urządzenie: {'GPU' if USE_GPU else 'CPU'} ({get_xp().__name__})")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    with measure_time("całkowite przygotowanie korpusu"):
        train_text, val_text = prepare_data()
    with measure_time("obliczenie skrótu korpusu"):
        corpus_digest = get_corpus_digest(train_text, val_text)
    resume_checkpoint_path = Path(CHECKPOINT_PATH) / "resume"
    best_val_loss = None
    early_stopping_state = None
    progress = {}
    context_extended = False

    if MODE == "new":
        if Path(CHECKPOINT_PATH).exists():
            print(f"UWAGA: Checkpoint {CHECKPOINT_PATH} już istnieje. Zostanie nadpisany.")
        clear_resume_checkpoint(resume_checkpoint_path)
        
        print("Wczytywanie istniejącego tokenizera...")
        tokenizer_path = Path(CHECKPOINT_PATH, "tokenizer.json")
        if tokenizer_path.exists():
            with open(tokenizer_path, "r", encoding="utf-8") as f:
                tokenizer = BPETokenizer.load(json.load(f))
        else:
            print("Brak tokenizera, trenuję nowy...")
            tokenizer = BPETokenizer()
            tokenizer.fit(train_text, vocab_size=VOCAB_SIZE)
        with measure_time("kodowanie korpusu tokenizerem"):
            train_tokens = tokenizer.encode(train_text)

        with measure_time("kodowanie części walidacyjnej"):
            val_tokens = tokenizer.encode(val_text)
        with measure_time("zapis tokenów do cache"):
            token_cache_path = get_token_cache_path(
                train_text,
                val_text,
                tokenizer,
            )
            save_token_cache(
                token_cache_path, train_tokens, val_tokens, tokenizer.vocab_size
            )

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
            corpus_digest,
            context_extended,
        )
        if previous_corpus_digest != corpus_digest or context_extended:
            if previous_corpus_digest != corpus_digest:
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
        train_tokens, val_tokens = load_or_encode_tokens(
            train_text,
            val_text,
            tokenizer,
        )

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
            BATCH_SIZE,
            shuffle=True,
            use_gpu=USE_GPU,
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
    trainer = GPTTrainer(model, optimizer, max_grad_norm=MAX_GRAD_NORM)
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
            start_batch=start_batch,
            shuffle_seed=SHUFFLE_SEED,
            checkpoint_metadata={
                "corpus_digest": corpus_digest,
                "lr_plan": lr_plan,
            },
            lr_schedule=make_lr_schedule(lr_plan),
        )
    save_corpus_digest(CHECKPOINT_PATH, corpus_digest)
    save_corpus_digest(resume_checkpoint_path, corpus_digest)

    print()
    print(f"Najlepsza epoka: {history.get('best_epoch')}")
    print(f"Najlepszy val loss: {history.get('best_val_loss')}")

    # Wczytaj najlepszy checkpoint do generacji
    with measure_time("wczytanie najlepszego checkpointu"):
        model, tokenizer = load_checkpoint(CHECKPOINT_PATH)
    
    print("\nGeneracja tekstu:\n")
    prompt = train_text[:20]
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
