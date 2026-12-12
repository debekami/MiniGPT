"""Build a tokenized corpus on disk, one document at a time.

A corpus directory holds:
  tokenizer.json  the BPE tokenizer the tokens were made with
  tokens.bin      uint16 tokens, train part then validation part
  meta.json       settings and digest; written last, so it marks completion
"""
import hashlib
import itertools
import json
import os
import struct
import tempfile
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from minigpt.tokenizer.bpe import BPETokenizer

_TOKEN_CACHE_HEADER = struct.Struct("<8sQQ")
_TOKEN_CACHE_MAGIC = b"MGPTTOK1"
_WRITE_BUFFER_TOKENS = 1_000_000
_PROGRESS_TOKENS = 10_000_000


@dataclass
class Corpus:
    tokenizer: Any
    train_tokens: np.ndarray
    val_tokens: np.ndarray
    digest: str


# ---------- tokens.bin ----------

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


def _write_json(path, data):
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    os.replace(temporary, path)


def tokenizer_digest(tokenizer):
    data = json.dumps(tokenizer.save(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


# ---------- documents ----------

def split_documents(rows, seed, max_characters, validation_every=10):
    """Yield (is_validation, text); the split depends only on the document id.

    One document in ``validation_every`` goes to validation. Validation stops
    taking documents once it is full, so a rate close to
    validation tokens / training tokens spreads it over the whole stream
    instead of taking it all from the beginning.
    """
    if validation_every < 2:
        raise ValueError("validation_every must be at least 2")
    for index, row in enumerate(rows):
        text = str(row.get("text") or "").strip()[:max_characters]
        if not text:
            continue
        document_id = str(row.get("document_id") or index)
        digest = hashlib.sha256(f"{seed}:{document_id}".encode("utf-8")).digest()
        yield int.from_bytes(digest[:8], "big") % validation_every == 0, text


def load_matching_tokenizer(directory, vocab_size):
    path = Path(directory) / "tokenizer.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("type") != "bpe":
        return None
    tokenizer = BPETokenizer.load(data)
    if tokenizer.vocab_size != vocab_size or tokenizer.eos_id is None:
        return None
    return tokenizer


def load_corpus(directory, settings, tokenizer):
    """Return the finished corpus, or None if it must be (re)built."""
    directory = Path(directory)
    try:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if (
            meta["settings"] != settings
            or meta["tokenizer"] != tokenizer_digest(tokenizer)
        ):
            return None
        train, validation = load_token_cache(
            directory / "tokens.bin", tokenizer.vocab_size
        )
        return Corpus(tokenizer, train, validation, meta["digest"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def prepare_corpus(
    directory,
    open_documents,
    *,
    settings: dict,
    vocab_size: int,
    train_tokens: int,
    val_tokens: int,
    tokenizer_characters: int,
    tokenizer=None,
) -> Corpus:
    """Load the corpus from ``directory``, building it first when needed.

    ``open_documents()`` starts the (is_validation, text) stream and is called
    only for a build, so a finished corpus needs no network access.
    """
    directory = Path(directory)
    settings = {**settings, "train_tokens": train_tokens, "val_tokens": val_tokens}
    if tokenizer is None:
        tokenizer = load_matching_tokenizer(directory, vocab_size)
    if tokenizer is not None:
        corpus = load_corpus(directory, settings, tokenizer)
        if corpus is not None:
            print(f"Wczytano gotowy korpus: {directory}")
            return corpus

    print(f"Przygotowuję korpus w {directory}...", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").unlink(missing_ok=True)
    documents = iter(open_documents())

    if tokenizer is None:
        # The same documents are then encoded, so nothing is read twice.
        sample, characters = [], 0
        for item in documents:
            sample.append(item)
            characters += 0 if item[0] else len(item[1])
            if characters >= tokenizer_characters:
                break
        print(f"Trenuję tokenizer na {characters:,} znaków...", flush=True)
        started = time.perf_counter()
        tokenizer = BPETokenizer()
        tokenizer.fit_chunks((text for is_val, text in sample if not is_val), vocab_size)
        print(
            f"Tokenizer gotowy: {tokenizer.vocab_size} tokenów "
            f"({time.perf_counter() - started:.0f} s)",
            flush=True,
        )
        documents = itertools.chain(sample, documents)
    _write_json(directory / "tokenizer.json", tokenizer.save())

    digest = _write_tokens(
        directory / "tokens.bin", documents, tokenizer, train_tokens, val_tokens
    )
    _write_json(directory / "meta.json", {
        "settings": settings,
        "tokenizer": tokenizer_digest(tokenizer),
        "digest": digest,
    })
    corpus = load_corpus(directory, settings, tokenizer)
    if corpus is None:
        raise RuntimeError(f"Nie udało się odczytać zapisanego korpusu: {directory}")
    return corpus


def _write_tokens(path, documents, tokenizer, train_limit, val_limit):
    eos_id = getattr(tokenizer, "eos_id", None)
    ending = tokenizer.encode("\n\n") if eos_id is None else [eos_id]
    hasher = hashlib.sha256(tokenizer_digest(tokenizer).encode("ascii"))
    temporary = path.with_name(f"{path.name}.tmp")
    validation = array("H")
    buffer = array("H")
    written = 0
    characters = 0
    started = time.perf_counter()
    next_report = _PROGRESS_TOKENS

    try:
        with temporary.open("wb") as output:
            output.write(bytes(_TOKEN_CACHE_HEADER.size))

            def flush():
                data = buffer.tobytes()
                output.write(data)
                hasher.update(data)
                del buffer[:]

            for is_validation, text in documents:
                train_count = written + len(buffer)
                if train_count >= train_limit and len(validation) >= val_limit:
                    break
                if is_validation:
                    room = val_limit - len(validation)
                    if room > 0:
                        validation.extend((tokenizer.encode(text) + ending)[:room])
                    continue
                room = train_limit - train_count
                if room <= 0:
                    continue
                buffer.extend((tokenizer.encode(text) + ending)[:room])
                characters += len(text)
                if len(buffer) >= _WRITE_BUFFER_TOKENS:
                    written += len(buffer)
                    flush()
                if written >= next_report:
                    elapsed = time.perf_counter() - started
                    left = (train_limit - written) * elapsed / written
                    print(
                        f"  {written / 1e6:.0f}/{train_limit / 1e6:.0f} mln tokenów | "
                        f"{elapsed / 60:.1f} min | zostało ok. {left / 60:.1f} min",
                        flush=True,
                    )
                    next_report = (written // _PROGRESS_TOKENS + 1) * _PROGRESS_TOKENS

            written += len(buffer)
            flush()
            if not written or not validation:
                raise ValueError("Korpus nie zawiera danych train lub validation")
            data = validation.tobytes()
            output.write(data)
            hasher.update(b"|validation|" + data)
            output.seek(0)
            output.write(_TOKEN_CACHE_HEADER.pack(
                _TOKEN_CACHE_MAGIC, written, len(validation)
            ))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

    print(
        f"Korpus gotowy: train {written:,} / val {len(validation):,} tokenów, "
        f"{characters / written:.2f} znaku na token"
    )
    if written < train_limit or len(validation) < val_limit:
        print("UWAGA: zbiór skończył się przed osiągnięciem limitu tokenów.")
    return hasher.hexdigest()
