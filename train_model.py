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
# v4: ok. 20 tokenów na parametr przy ok. 43 mln parametrów, ok. 14 h na 2x T4
# (MiniGPTv3: 600 mln przy 30 mln, MiniGPTv2: 100 mln).
TRAIN_TOKENS = 850_000_000
VALIDATION_TOKENS = 500_000
TOKENIZER_CHARACTERS = 40_000_000  # na tylu znakach uczy się tokenizer (więcej dla 8192)
GOLLEM_MAX_DOCUMENT_CHARACTERS = 50_000
# Bufor tasowania strumienia (dokumenty). v3 miał 1000, przez co kolejne
# fragmenty korpusu różniły się źródłami.
GOLLEM_SHUFFLE_BUFFER = 10_000
GOLLEM_SPLIT_SEED = 42
# Co który dokument idzie do walidacji. Ok. TRAIN_TOKENS / VALIDATION_TOKENS
# / 2: walidacja zbiera się z ok. 60% strumienia, a nie z jego początku
# (v3: co 10., czyli z pierwszych ok. 5 mln tokenów).
GOLLEM_VALIDATION_EVERY = 1_000
# Gotowe tokeny i tokenizer (tryb prepare). Gotowy korpus z innej sesji:
# --data /kaggle/input/... (tylko odczyt, nic nie jest tam zapisywane).
DATA_PATH = "/kaggle/working/corpus"
CHECKPOINT_PATH = "/kaggle/working/checkpoints/MiniGPTv4"
FINETUNE_CHECKPOINT_PATH = "/kaggle/working/checkpoints/MiniGPTv4_SFT"
# FINETUNE_DATASET_ID = "shefowl/polish-sft-synthetic"
# Plik z repozytorium; można też podać nazwę zbioru z Hugging Face.
FINETUNE_DATASET_ID = str(Path(__file__).resolve().parent / "sft_data" / "my_sft.jsonl")
FINETUNE_MAX_EXAMPLES = 5500
FINETUNE_MAX_TEXT_CHARACTERS = 1_500
FINETUNE_CONTEXT_LENGTH = 256
FINETUNE_BATCH_SIZE = 16
FINETUNE_EPOCHS = 3
FINETUNE_LEARNING_RATE = 2e-4  # szczyt; potem spada jak w pretrainingu
FINETUNE_MATH_EXAMPLES = 2_500  # działania z generatora; 0 wyłącza. Było 10 000: matma przeważała nad resztą SFT i model widział działanie w każdej liczbie
FINETUNE_CHAT_REPEATS = 2  # ile razy na epokę powtórzyć rozmowy (więcej = wkuwanie zdań)
# Sytuacje z sft_data/sytuacje/ (wiele sformułowań każdej); 0 wyłącza.
FINETUNE_INTENT_REPEATS = 3
# Działania w odpowiedziach liczy kalkulator (minigpt.tools.calculator);
# model uczy się go wywoływać. False = model liczy sam, jak dotąd.
FINETUNE_CALCULATOR = True
FINETUNE_KNOWLEDGE_REPEATS = 3  # ile razy na epokę powtórzyć wiedzę ogólną; 0 wyłącza
# Pytania o datę i godzinę z sft_data/zegar/ (model pyta zegar, jak kalkulator);
# tyle razy na epokę, za każdym razem z inną chwilą. 0 albo
# FINETUNE_CALCULATOR = False wyłącza.
FINETUNE_CLOCK_REPEATS = 6
# Pytania, na które model nie może znać odpowiedzi (zmyślone osoby, miejsca,
# firmy, zbyt szczegółowe fakty, życie użytkownika) -> "nie wiem".
# Szablony w sft_data/niewiem/. 0 wyłącza.
FINETUNE_UNKNOWN_EXAMPLES = 600
# NEFTune: losowy szum na embeddingach tokenów w czasie SFT (alpha / sqrt(L*d)),
# żeby model mniej wkuwał zdania na pamięć. 0 wyłącza; typowo 5-15.
FINETUNE_NEFTUNE_ALPHA = 5.0
# Taka część tokenów każdej epoki SFT to zwykły tekst z korpusu pretrainingu,
# żeby wąskie dane SFT nie zabierały modelowi języka. Potrzebny jest
# przygotowany korpus w DATA_PATH (albo --data); bez niego SFT idzie bez tego.
FINETUNE_PRETRAIN_SHARE = 0.05
FINETUNE_MULTI_TURN = 6_000  # rozmowy z kilkoma wiadomościami
FINETUNE_PATIENCE = 2

VOCAB_SIZE = 8192  # razem z EOS (MiniGPTv2: 4096)
# <|user|> i <|assistant|> jako osobne tokeny (jak EOS), dopisane za
# słownikiem BPE i dopełnione zapasowymi do wielokrotności 8 (8192 -> 8200).
# Korpus ich nie zawiera, więc przygotowanego korpusu nie trzeba budować od
# nowa. Tylko dla trybu "new"; "continue" i "finetune" biorą tokenizer z
# checkpointu (MiniGPTv2 czyta role jak zwykły tekst).
ROLE_TOKENS = True
CONTEXT_LENGTH = 256
DATASET_STRIDE = 256  # równy kontekstowi: każdy token raz na epokę
BATCH_SIZE = 16
EPOCHS = 1
EARLY_STOPPING_PATIENCE = 3
# Dla batcha 32 (2 GPU x 16). v3 (8 warstw) miał 0.0014; głębszy model
# dostaje trochę mniej, bo jest mniej stabilny, a nieudany bieg to 14 h.
LEARNING_RATE = 0.0012
LOG_EVERY = 100  # co ile kroków wypisać loss i szybkość
SAVE_EVERY = 1_000  # co ile kroków zapisać checkpoint do wznowienia
EVAL_EVERY = 2_000  # co ile kroków walidacja i zapis najlepszego modelu
SHUFFLE_SEED = 42
MAX_GRAD_NORM = 1.0
# Faza końcowa pretrainingu: taka część tokenów treningowych (co 10. dokument
# całego korpusu) idzie na koniec, przy najniższym LR, na dłuższym kontekście
# i na lepszych danych (annealing). 0 wyłącza fazę.
FINAL_PHASE_FRACTION = 0.1
# Kontekst w fazie końcowej. Tylko z RoPE; model z tablicą pozycji zostaje
# przy swoim kontekście (ale lepsze dane dostaje).
FINAL_CONTEXT_LENGTH = 512
# Batch w fazie końcowej: tyle samo tokenów na krok co w głównej fazie.
FINAL_BATCH_SIZE = BATCH_SIZE * CONTEXT_LENGTH // FINAL_CONTEXT_LENGTH
# Część tokenów fazy końcowej z rozmów i zadań z danych SFT (tylko ich część
# treningowa). Reszta to dokumenty korpusu, które przeszły filtr jakości.
ANNEAL_DIALOGUE_SHARE = 0.1
# Filtr jakości dokumentów: min. długość i min. udział różnych trójek tokenów
# (powtarzające się menu, listy linków i spam mają go niski).
ANNEAL_MIN_DOCUMENT_TOKENS = 64
ANNEAL_MIN_DISTINCT_TRIGRAMS = 0.6
WARMUP_STEPS = 500  # nie więcej niż 5% planu
MIN_LR_RATIO = 0.1  # LR na końcu planu = LEARNING_RATE * MIN_LR_RATIO

EMBEDDING_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 12  # v4 (MiniGPTv3: 8)

# Pretraining bez dropoutu: przy jednej epoce każdy fragment korpusu model
# widzi raz, nie ma czego wkuwać na pamięć, a dropout tylko spowalnia naukę.
DROPOUT = 0.0
# W SFT dane się powtarzają (kilka epok, powtórzenia rozmów), więc tam zostaje.
FINETUNE_DROPOUT = 0.1
# AdamW jak w LLM-ach: beta2 0.95 szybciej reaguje na skok gradientu niż
# 0.999 (mniej skoków loss), weight decay 0.1 (tylko wagi macierzy, nie
# biasy, normy ani embeddingi). Dotyczy też "continue" i "finetune".
ADAM_BETA2 = 0.95
WEIGHT_DECAY = 0.1
# Warstwa wyjściowa używa macierzy embeddingu (MiniGPTv2: osobna macierz).
TIE_EMBEDDINGS = True
# Pozycje tokenów: "rope" (obrót zapytań i kluczy w atencji, uczy się
# odległości między tokenami) albo "learned" (tablica pozycji, MiniGPTv1/v2).
# Dotyczy tylko trybu "new"; "continue" i "finetune" biorą to z checkpointu.
POSITIONAL_ENCODING = "rope"
# Normalizacja: "rmsnorm" (bez średniej i bez beta, szybsza) albo "layernorm".
NORM = "rmsnorm"
# Warstwa MLP: "swiglu" (bramka silu(xW) * xV, ok. tyle samo wag co GELU)
# albo "gelu" (MiniGPTv1/v2). Obie tylko dla trybu "new", jak POSITIONAL_ENCODING.
FEED_FORWARD = "swiglu"

# Mixed precision: mnożenia macierzy w float16 (tensor cores T4), wagi,
# LayerNorm, softmax i loss w float32. Działa tylko z USE_GPU = True.
MIXED_PRECISION = True
# Ile batchy składa się na jeden krok optymalizatora. Krok widzi wtedy
# BATCH_SIZE * NUM_GPUS * GRAD_ACCUMULATION_STEPS przykładów przy pamięci
# zajętej jak dla jednego batcha. Większy krok zwykle znosi wyższy LR.
GRAD_ACCUMULATION_STEPS = 1
FINETUNE_GRAD_ACCUMULATION_STEPS = 1

import numpy as np

from minigpt.autograd.amp import GradScaler
from minigpt.autograd.tensor_optim import AdamW, warmup_cosine
from minigpt.data.anneal import build_anneal_tokens, encode_dialogue, split_final_documents
from minigpt.data.chat_sft import key, multi_turn_rows, small_talk_rows, vary_prompt
from minigpt.data.clock_sft import clock_prompts, clock_rows
from minigpt.data.corpus import (
    load_token_cache,
    prepare_corpus,
    save_token_cache,  # noqa: F401 - re-exported
    split_documents,
)
from minigpt.data.dataloader import DataLoader
from minigpt.data.dataset import TextDataset
from minigpt.data.intents_sft import intent_rows
from minigpt.data.knowledge_sft import knowledge_rows
from minigpt.data.math_sft import generate_math_rows, is_held_out
from minigpt.data.unknown_sft import unknown_prompts, unknown_rows
from minigpt.generation.generator import generate
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint, load_training_checkpoint
from minigpt.tokenizer.special import ROLE_TOKENS as ROLE_TOKEN_NAMES
from minigpt.tokenizer.special import VOCAB_MULTIPLE
from minigpt.tools.calculator import annotate, calculator_for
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
    """Batch of one loader step: every GPU gets per_gpu examples."""
    return per_gpu * NUM_GPUS


def use_mixed_precision():
    """float16 only pays off on a GPU; NumPy has no fast float16 product."""
    return MIXED_PRECISION and USE_GPU


def make_optimizer(model, learning_rate):
    return AdamW(
        model.parameters(),
        learning_rate=learning_rate,
        beta2=ADAM_BETA2,
        weight_decay=WEIGHT_DECAY,
        decay_mask=model.weight_decay_mask(),
    )


def apply_optimizer_settings(optimizer):
    """A restored optimizer keeps its moments; the settings come from here."""
    optimizer.beta2 = ADAM_BETA2
    optimizer.weight_decay = WEIGHT_DECAY


def optimizer_steps(batches, accumulation):
    """Optimizer steps in an epoch of ``batches`` loader batches."""
    return -(-batches // accumulation)


def training_loader_on_gpu():
    """With several GPUs the batch is split on the CPU, so it stays in RAM."""
    return USE_GPU and NUM_GPUS == 1


def make_trainer(model, optimizer, accumulation=1, scaler_state=None):
    scaler = None
    if use_mixed_precision():
        scaler = GradScaler()
        if scaler_state:
            # The scale found in the last session; saves a few skipped steps.
            scaler.load_state_dict(scaler_state)
    parallel = None
    if NUM_GPUS > 1:
        with measure_time(f"kopie modelu na {NUM_GPUS} kartach"):
            parallel = DataParallel(model, NUM_GPUS)
    return GPTTrainer(
        model,
        optimizer,
        max_grad_norm=MAX_GRAD_NORM,
        data_parallel=parallel,
        grad_accumulation_steps=accumulation,
        mixed_precision=use_mixed_precision(),
        grad_scaler=scaler,
    )


def describe_devices(per_gpu, accumulation=1):
    if not USE_GPU:
        text = "CPU"
    elif NUM_GPUS == 1:
        text = "1 GPU"
    else:
        text = (
            f"{NUM_GPUS} GPU, batch {per_gpu} na kartę = "
            f"{training_batch_size(per_gpu)} na krok"
        )
    if accumulation > 1:
        text += (
            f", akumulacja {accumulation} batchy = "
            f"{training_batch_size(per_gpu) * accumulation} przykładów "
            "na krok optymalizatora"
        )
    if use_mixed_precision():
        text += ", mixed precision fp16"
    return text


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
    return split_documents(
        rows, GOLLEM_SPLIT_SEED, GOLLEM_MAX_DOCUMENT_CHARACTERS, GOLLEM_VALIDATION_EVERY
    )

def with_role_tokens(tokenizer):
    """A copy of the corpus tokenizer with the role tokens appended."""
    if not hasattr(tokenizer, "add_special_tokens"):
        return tokenizer
    copy = type(tokenizer).load(tokenizer.save())
    copy.add_special_tokens(ROLE_TOKEN_NAMES, VOCAB_MULTIPLE)
    return copy


def corpus_tokenizer(tokenizer):
    """The tokenizer the corpus was made with (no role tokens)."""
    if getattr(tokenizer, "special_tokens", None):
        return tokenizer.without_special_tokens()
    return tokenizer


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
            "validation_every": GOLLEM_VALIDATION_EVERY,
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

def resolve_start_batch(progress, batches_per_epoch, phase="main"):
    batch = progress.get("batch_in_epoch", 0)
    if not batch or progress.get("phase", "main") != phase:
        return 0
    if (
        progress.get("batches_per_epoch") != batches_per_epoch
        or progress.get("shuffle_seed") != SHUFFLE_SEED
        or not 0 < batch < batches_per_epoch
    ):
        print("Zmienił się podział na batche; przerwana epoka zacznie się od początku.")
        return 0
    return batch

def resolve_lr_plan(progress, optimizer_step, batches_per_epoch, final_steps=0):
    """Return (plan, epochs): an unfinished saved plan or a new one.

    A new plan has EPOCHS epochs of ``batches_per_epoch`` optimizer steps,
    then ``final_steps`` of the final phase; ``epochs`` is how many main
    epochs are left (0: only the final phase is). The plan keeps the cosine
    in one piece across interrupted sessions and across both phases.
    """
    plan = progress.get("lr_plan")
    if (
        plan is not None
        and plan["batches_per_epoch"] == batches_per_epoch
        and plan.get("final_steps", 0) == final_steps
    ):
        end = plan["start_step"] + plan["total_steps"]
        if plan["start_step"] <= optimizer_step < end:
            main_end = end - final_steps
            remaining = max(0, main_end - optimizer_step)
            return plan, -(-remaining // batches_per_epoch)
    return {
        "start_step": optimizer_step,
        "total_steps": EPOCHS * batches_per_epoch + final_steps,
        "batches_per_epoch": batches_per_epoch,
        "final_steps": final_steps,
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
    if getattr(model, "positional", "learned") == "rope":
        # RoPE has no position table: longer tables of angles are made
        # on the fly, the weights stay as they are.
        model.context_length = context_length
        model.embedding.context_length = context_length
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

def filter_sft_rows(dataset):
    """Return (rows, rejected for format, rejected for length) of an SFT set."""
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

    return rows, rejected_format, rejected_chars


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
    clock, clock_validation, clock_questions = [], [], []
    if FINETUNE_CLOCK_REPEATS and FINETUNE_CALCULATOR:
        clock, clock_validation = clock_rows(
            excluded=[row["prompt"] for row in evaluation_rows],
            repeats=FINETUNE_CLOCK_REPEATS,
        )
        # Every phrasing, also the held-out ones: no other answer for them.
        clock_questions = [{"prompt": prompt} for prompt in clock_prompts()]
    unknown, unknown_validation = [], []
    if FINETUNE_UNKNOWN_EXAMPLES:
        unknown, unknown_validation = unknown_rows(
            FINETUNE_UNKNOWN_EXAMPLES,
            excluded=[row["prompt"] for row in evaluation_rows],
        )
        clock_questions += [{"prompt": prompt} for prompt in unknown_prompts()]
    knowledge, knowledge_validation = [], []
    if FINETUNE_KNOWLEDGE_REPEATS:
        knowledge, knowledge_validation = knowledge_rows(excluded=[
            row["prompt"] for row in evaluation_rows + small_talk + clock_questions
        ])
    intents, intent_validation = [], []
    if FINETUNE_INTENT_REPEATS:
        # Already repeated: every message once as written, then as typed.
        intents, intent_validation = intent_rows(
            excluded=[
                row["prompt"] for row in
                evaluation_rows + small_talk + knowledge + knowledge_validation
                + clock_questions
            ],
            repeats=FINETUNE_INTENT_REPEATS,
        )
    # A question taught here must not get another answer from my_sft.jsonl.
    essential = {
        key(row["prompt"]) for row in
        small_talk + knowledge + knowledge_validation + intents + intent_validation
        + clock_questions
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
    training += intents + unknown
    chat_validation += (
        knowledge_validation + intent_validation + clock_validation
        + unknown_validation
    )
    history = list(training)
    # Not in the history: a history shows what the user saw, without calls.
    training += clock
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
        # An earlier answer shown without its calculator call must not be
        # learned: the model would learn to calculate without the tool.
        training = [
            {**row, "history": [
                [user, answer, trained and annotate(answer) == answer]
                for user, answer, trained in row["history"]
            ]} if row.get("history") else row
            for row in training
        ]
    return training, chat_validation, math_validation


def sft_tokenizer(tokenizer):
    """A copy of the tokenizer as fine-tuning uses it (single digits)."""
    if not getattr(tokenizer, "split_chunks", False):
        return tokenizer
    copy = type(tokenizer).load(tokenizer.save())
    copy.use_single_digits()
    return copy


def anneal_dialogues(tokenizer):
    """Training rows of fine-tuning as tokens; [] if there is no SFT data."""
    if not ANNEAL_DIALOGUE_SHARE:
        return []
    try:
        rows = filter_sft_rows(load_sft_dataset())[0]
        training = mix_sft_rows(rows)[0]
    except (FileNotFoundError, OSError, ValueError, ImportError) as error:
        print(f"UWAGA: faza końcowa bez rozmów SFT ({error}).")
        return []
    encoder = sft_tokenizer(tokenizer)
    return [encode_dialogue(row, encoder) for row in training]


def final_phase_tokens(tail_tokens, tokenizer):
    """Annealing data made of the last tokens of the training corpus."""
    eos_id = getattr(tokenizer, "eos_id", None)
    if eos_id is None:
        # Old character tokenizers: no document boundaries to filter by.
        print("Faza końcowa bez filtra i rozmów: tokenizer nie ma tokenu EOS.")
        return np.asarray(tail_tokens)
    tokens, stats = build_anneal_tokens(
        np.asarray(tail_tokens),
        eos_id,
        anneal_dialogues(tokenizer),
        dialogue_share=ANNEAL_DIALOGUE_SHARE,
        min_tokens=ANNEAL_MIN_DOCUMENT_TOKENS,
        min_distinct_trigrams=ANNEAL_MIN_DISTINCT_TRIGRAMS,
    )
    print(
        f"Faza końcowa: z {stats['documents']:,} dokumentów zostało "
        f"{stats['kept_documents']:,} ({stats['kept_tokens']:,} z "
        f"{stats['corpus_tokens']:,} tokenów); dodano {stats['dialogues']:,} "
        f"rozmów SFT ({stats['dialogue_tokens']:,} tokenów)"
    )
    return tokens


def final_context_length(model):
    if getattr(model, "positional", "learned") != "rope":
        return model.context_length
    return max(FINAL_CONTEXT_LENGTH, model.context_length)


def pretraining_windows(tokenizer, window, wanted_tokens, seed=48):
    """Random windows of the prepared corpus for the SFT mix, or [].

    The corpus must have been made with this model's tokenizer.
    """
    path = Path(DATA_PATH)
    if not hasattr(tokenizer, "save"):
        return []  # old character tokenizers: no prepared corpus
    try:
        data = json.loads((path / "tokenizer.json").read_text(encoding="utf-8"))
        same = (
            data.get("merges") == tokenizer.save()["merges"]
            and data.get("eos_id") == getattr(tokenizer, "eos_id", None)
        )
        if not same:
            print(f"UWAGA: korpus w {path} ma inny tokenizer; SFT bez tekstu z korpusu.")
            return []
        tokens, _validation = load_token_cache(path / "tokens.bin", tokenizer.vocab_size)
    except (OSError, ValueError, KeyError) as error:
        print(f"UWAGA: brak korpusu w {path} ({error}); SFT bez tekstu z korpusu. "
              "Gotowy korpus wskaż opcją --data.")
        return []
    count = max(1, round(wanted_tokens / window))
    if len(tokens) <= window + 1:
        return []
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(tokens) - window - 1, size=count)
    return [np.asarray(tokens[start:start + window + 1]) for start in starts]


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
        rows, rejected_format, rejected_chars = filter_sft_rows(dataset)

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
    # As in pretraining (before single digits): matches the prepared corpus.
    base_tokenizer = type(tokenizer).load(tokenizer.save()) if hasattr(
        tokenizer, "save"
    ) else tokenizer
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
    if training_dataset.trained_history_answers:
        print(
            f"Rozmowy wieloturowe: trenowane także "
            f"{training_dataset.trained_history_answers:,} wcześniejszych odpowiedzi"
        )
    if FINETUNE_PRETRAIN_SHARE:
        with measure_time("domieszka tekstu z korpusu"):
            sft_tokens = training_dataset.trained_tokens()
            wanted = sft_tokens * FINETUNE_PRETRAIN_SHARE / (1 - FINETUNE_PRETRAIN_SHARE)
            added = training_dataset.add_text_windows(
                pretraining_windows(corpus_tokenizer(base_tokenizer), model.context_length, wanted)
            )
        if added:
            print(
                f"Tekst z korpusu: {added:,} tokenów "
                f"({added / (added + sft_tokens):.1%} tokenów epoki SFT)"
            )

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
        model.set_dropout(FINETUNE_DROPOUT)
        model.set_neftune(FINETUNE_NEFTUNE_ALPHA)
        optimizer = make_optimizer(model, FINETUNE_LEARNING_RATE)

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

    print(
        "Urządzenia: "
        + describe_devices(FINETUNE_BATCH_SIZE, FINETUNE_GRAD_ACCUMULATION_STEPS)
    )
    trainer = make_trainer(model, optimizer, FINETUNE_GRAD_ACCUMULATION_STEPS)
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
                    "total_steps": FINETUNE_EPOCHS * optimizer_steps(
                        len(training_loader), FINETUNE_GRAD_ACCUMULATION_STEPS
                    ),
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
        "Która godzina?", "Jaki dziś dzień?",
    ):
        prompt = f"<|user|>: {question}\n<|assistant|>:"
        answer = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=64,
            repetition_penalty=1.3,
            # Shown with the calls, to see whether the model uses the calculator.
            tool=calculator_for(prompt) if FINETUNE_CALCULATOR else None,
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
    parser.add_argument(
        "--data",
        default=None,
        help="Folder of a prepared corpus (overrides DATA_PATH)",
    )
    return parser


def main(argv=None):
    global MODE, PROFILE_BATCHES, NUM_GPUS, DATA_PATH

    args = build_parser().parse_args(argv)
    MODE = args.mode
    PROFILE_BATCHES = args.profile_batches
    if args.gpus is not None:
        NUM_GPUS = args.gpus
    if args.data is not None:
        DATA_PATH = args.data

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
    print(
        f"Urządzenie: {describe_devices(BATCH_SIZE, GRAD_ACCUMULATION_STEPS)} "
        f"({get_xp().__name__})"
    )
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
        if ROLE_TOKENS:
            tokenizer = with_role_tokens(tokenizer)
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
                dropout=DROPOUT,
                tie_embeddings=TIE_EMBEDDINGS,
                positional=POSITIONAL_ENCODING,
                norm=NORM,
                feed_forward=FEED_FORWARD,
            )
            optimizer = make_optimizer(model, LEARNING_RATE)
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
            corpus = prepare_data(corpus_tokenizer(tokenizer))
        # The checkpoint stores the scheduled value; the config sets the peak.
        optimizer.learning_rate = LEARNING_RATE
        apply_optimizer_settings(optimizer)
        # Pretraining runs without dropout whatever the checkpoint had.
        model.set_dropout(DROPOUT)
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
            optimizer = make_optimizer(model, LEARNING_RATE)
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
    if DATASET_STRIDE > CONTEXT_LENGTH:
        raise ValueError(
            f"DATASET_STRIDE ({DATASET_STRIDE}) nie może być większy od "
            f"CONTEXT_LENGTH ({CONTEXT_LENGTH}); część tokenów byłaby pomijana."
        )
    if not 0 <= FINAL_PHASE_FRACTION < 1:
        raise ValueError("FINAL_PHASE_FRACTION musi być w przedziale [0, 1)")

    main_tokens, final_tokens = train_tokens, None
    if FINAL_PHASE_FRACTION:
        with measure_time("dane fazy końcowej (filtr dokumentów, rozmowy SFT)"):
            # Co 10. dokument całego korpusu, nie jego koniec (zob. anneal.py).
            main_tokens, final_documents = split_final_documents(
                train_tokens, getattr(tokenizer, "eos_id", None), FINAL_PHASE_FRACTION
            )
            final_tokens = final_phase_tokens(final_documents, tokenizer)
    final_context = final_context_length(model)
    final_batch = max(1, BATCH_SIZE * CONTEXT_LENGTH // final_context)
    if final_context == FINAL_CONTEXT_LENGTH:
        final_batch = FINAL_BATCH_SIZE

    def loaders(tokens, context, per_gpu, stride):
        train = DataLoader(
            TextDataset(tokens, context, stride=stride),
            training_batch_size(per_gpu),
            shuffle=True,
            use_gpu=training_loader_on_gpu(),
        )
        validation = DataLoader(
            TextDataset(val_tokens, context, stride=context),
            per_gpu,
            shuffle=False,
            use_gpu=USE_GPU,
        )
        return train, validation

    with measure_time("utworzenie okien i DataLoaderów"):
        train_loader, val_loader = loaders(
            main_tokens, CONTEXT_LENGTH, BATCH_SIZE, DATASET_STRIDE
        )
        final_loaders = (
            loaders(final_tokens, final_context, final_batch, final_context)
            if final_tokens is not None else None
        )

    print(f"Parametry modelu: {sum(p.data.size for p in model.parameters()):,}")
    print(f"Tokeny (train/val): {len(train_tokens):,} / {len(val_tokens):,}")
    steps_per_epoch = optimizer_steps(len(train_loader), GRAD_ACCUMULATION_STEPS)
    final_steps = (
        optimizer_steps(len(final_loaders[0]), GRAD_ACCUMULATION_STEPS)
        if final_loaders else 0
    )
    lr_plan, epochs = resolve_lr_plan(
        progress, optimizer.t, steps_per_epoch, final_steps
    )
    in_final = final_loaders is not None and epochs == 0
    phase = "final" if in_final else "main"
    phase_loader = final_loaders[0] if in_final else train_loader
    start_batch = resolve_start_batch(progress, len(phase_loader), phase)
    if start_batch == 0 and progress.get("batch_in_epoch") and not in_final:
        # The interrupted epoch restarts, so its old plan no longer lines up.
        # (An interrupted final phase just starts again from its beginning.)
        progress = {}
        lr_plan, epochs = resolve_lr_plan(
            progress, optimizer.t, steps_per_epoch, final_steps
        )
    plan_done = optimizer.t - lr_plan["start_step"]
    print(
        f"Plan LR: szczyt {LEARNING_RATE:g}, koniec {LEARNING_RATE * MIN_LR_RATIO:g}, "
        f"krok {plan_done:,}/{lr_plan['total_steps']:,}"
        + (f" (w tym faza końcowa: {final_steps:,})" if final_steps else "")
    )
    if final_loaders:
        print(
            f"Faza końcowa: kontekst {final_context}, batch {final_batch} na kartę, "
            f"{len(final_tokens):,} tokenów"
        )
    if plan_done:
        print(
            "Dokańczam przerwany plan: "
            + ("została faza końcowa" if in_final else f"epok do przejścia {epochs}")
            + " (EPOCHS pominięte)"
        )
    print(
        f"Start: {'faza końcowa' if in_final else f'epoka {start_epoch + 1}'}, "
        f"krok {start_batch + 1}/{len(phase_loader)}"
    )

    optimizer.set_decay_mask(model.weight_decay_mask())
    print(
        f"Architektura: pozycje {getattr(model, 'positional', 'learned')}, "
        f"norma {getattr(model, 'norm_type', 'layernorm')}, "
        f"MLP {getattr(model, 'feed_forward', 'gelu')}, dropout {model.dropout}"
    )
    scaler_state = progress.get("grad_scaler")

    def run_phase(name, loader, validation, phase_epochs, first_epoch,
                  first_batch, best, stopping_state):
        trainer = make_trainer(
            model, optimizer, GRAD_ACCUMULATION_STEPS, scaler_state=scaler_state,
        )
        history = trainer.fit(
            loader,
            epochs=phase_epochs,
            validation_loader=validation,
            early_stopping=EarlyStopping(patience=EARLY_STOPPING_PATIENCE),
            checkpoint_path=CHECKPOINT_PATH,
            tokenizer=tokenizer,
            profile_batches=PROFILE_BATCHES if name == "main" else 0,
            resume_checkpoint_path=str(resume_checkpoint_path),
            start_epoch=first_epoch,
            best_val_loss=best,
            early_stopping_state=stopping_state,
            log_every=LOG_EVERY,
            save_every=SAVE_EVERY,
            eval_every=EVAL_EVERY,
            start_batch=first_batch,
            shuffle_seed=SHUFFLE_SEED,
            checkpoint_metadata={
                "corpus_digest": corpus.digest,
                "lr_plan": lr_plan,
                "phase": name,
            },
            lr_schedule=make_lr_schedule(lr_plan),
        )
        state = trainer.grad_scaler.state_dict() if trainer.grad_scaler else None
        return history, state

    print("\nRozpoczynam trening...\n")
    history = {}
    with measure_time("trening modelu wraz z walidacją i checkpointami", sync_gpu=True):
        if not in_final:
            history, scaler_state = run_phase(
                "main", train_loader, val_loader, epochs, start_epoch,
                start_batch, best_val_loss, early_stopping_state,
            )
            start_epoch += epochs
            start_batch = 0
        if final_loaders is not None:
            previous_context = model.context_length
            extend_model_context(model, final_context)
            print(
                f"\nFaza końcowa (annealing): kontekst {previous_context} -> "
                f"{model.context_length}, LR {optimizer.learning_rate:.2e} i maleje\n"
            )
            # Validation on the longer context is not comparable with the
            # main phase: the best model of the final phase is the result.
            resumed = in_final and progress.get("phase") == "final"
            history, scaler_state = run_phase(
                "final", *final_loaders, 1, start_epoch, start_batch,
                best_val_loss if resumed else None,
                early_stopping_state if resumed else None,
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
