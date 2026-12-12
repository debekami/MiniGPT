"""Data for the last phase of pretraining (annealing).

At the end of pretraining the learning rate is low and the model keeps best
what it sees then. So the last phase gets better data than the rest:

* documents of the corpus that pass a simple quality filter: not too short
  and not repetitive (lists of links, repeated menus, spam),
* dialogues and tasks from the fine-tuning data (training part only, never
  evaluation or validation questions), written exactly as fine-tuning
  writes them, so fine-tuning starts from a model that knows the format.

The filter is only a heuristic. Truly hand-picked texts (an encyclopedia,
books) would need another source.
"""
import random

import numpy as np

from minigpt.data.dialogue import dialogue_pieces


def split_on_eos(tokens, eos_id) -> list[np.ndarray]:
    """Documents of a token stream; each keeps its closing EOS."""
    tokens = np.asarray(tokens)
    ends = np.flatnonzero(tokens == eos_id) + 1
    pieces = np.split(tokens, ends)
    return [piece for piece in pieces if piece.size]


def split_final_documents(tokens, eos_id, fraction) -> tuple[np.ndarray, np.ndarray]:
    """Return (main, final): the tokens of the main phase and of the final one.

    Every k-th document (k = 1 / fraction) of the whole corpus goes to the
    final phase, so it has the same mix of sources as the rest. The streamed
    corpus changes along the way; taking its last part instead gave the final
    phase other kinds of text than the validation set (MiniGPTv3). Without an
    EOS token there are no documents and the last part is used.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    tokens = np.asarray(tokens)
    if eos_id is None:
        split = int(len(tokens) * (1 - fraction))
        return tokens[:split], tokens[split:]
    ends = np.flatnonzero(tokens == eos_id) + 1
    if ends.size == 0 or ends[-1] != tokens.size:
        ends = np.append(ends, tokens.size)
    lengths = np.diff(ends, prepend=0)
    every = max(2, round(1 / fraction))
    final_documents = np.arange(lengths.size) % every == every - 1
    in_final = np.repeat(final_documents, lengths)
    return tokens[~in_final], tokens[in_final]


def distinct_trigram_ratio(document) -> float:
    """Share of distinct token trigrams; low for repeated text."""
    document = np.asarray(document, dtype=np.int64)
    if document.size < 3:
        return 1.0
    trigrams = (document[:-2] << 32) ^ (document[1:-1] << 16) ^ document[2:]
    return np.unique(trigrams).size / trigrams.size


def is_good_document(document, min_tokens=64, min_distinct_trigrams=0.6) -> bool:
    return (
        len(document) >= min_tokens
        and distinct_trigram_ratio(document) >= min_distinct_trigrams
    )


def encode_dialogue(row, tokenizer) -> list[int]:
    """One fine-tuning row as tokens, the same way InstructionDataset does."""
    eos_id = getattr(tokenizer, "eos_id", None)
    prompt, answer = dialogue_pieces(row, "\n" if eos_id is None else "")
    tokens = tokenizer.encode("".join(text for text, _ in prompt))
    for piece, _trained in answer:
        tokens += tokenizer.encode(piece)
    if eos_id is not None:
        tokens.append(eos_id)
    return tokens


def build_anneal_tokens(
    corpus_tokens,
    eos_id,
    dialogues: list[list[int]],
    dialogue_share: float = 0.2,
    seed: int = 46,
    min_tokens: int = 64,
    min_distinct_trigrams: float = 0.6,
) -> tuple[np.ndarray, dict]:
    """Return (tokens of the phase, statistics).

    The good documents of ``corpus_tokens`` stay; the dialogues are added
    until they make ``dialogue_share`` of the result (repeated if there are
    too few). Documents and dialogues are shuffled together, deterministically.
    """
    if not 0 <= dialogue_share < 1:
        raise ValueError("dialogue_share must be in [0, 1)")
    documents = split_on_eos(corpus_tokens, eos_id)
    kept = [d for d in documents if is_good_document(d, min_tokens, min_distinct_trigrams)]
    kept_tokens = sum(len(d) for d in kept)

    added = []
    if dialogues and dialogue_share:
        target = int(kept_tokens * dialogue_share / (1 - dialogue_share))
        rng = random.Random(seed)
        order = []
        total = 0
        while total < target:
            batch = list(range(len(dialogues)))
            rng.shuffle(batch)
            for index in batch:
                order.append(index)
                total += len(dialogues[index])
                if total >= target:
                    break
        added = [np.asarray(dialogues[i]) for i in order]

    pieces = kept + added
    random.Random(seed + 1).shuffle(pieces)
    dtype = np.asarray(corpus_tokens).dtype
    tokens = (
        np.concatenate(pieces).astype(dtype, copy=False)
        if pieces else np.empty(0, dtype=dtype)
    )
    stats = {
        "documents": len(documents),
        "kept_documents": len(kept),
        "corpus_tokens": int(np.asarray(corpus_tokens).size),
        "kept_tokens": kept_tokens,
        "dialogue_tokens": int(sum(len(d) for d in added)),
        "dialogues": len(added),
    }
    return tokens, stats
