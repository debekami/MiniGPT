from __future__ import annotations

from collections import Counter


def get_pair_stats(tokens: list[int]) -> dict[tuple[int, int], int]:
    stats: Counter[tuple[int, int]] = Counter()
    for a, b in zip(tokens, tokens[1:]):
        stats[(a, b)] += 1
    return dict(stats)


def merge_pair(
    tokens: list[int],
    pair: tuple[int, int],
    new_id: int,
) -> list[int]:
    result: list[int] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


class BPETokenizer:
    """
    Byte-level BPE (GPT-2 style).

    - Start: 256 tokenów bajtowych (id 0..255).
    - Trening: iteracyjne scalanie najczęstszej pary.
    - vocab:    {id: bytes}      -> finalne tokeny (bajty)
    - merges:   {id: (a, b)}     -> przepis, w kolejności nauki
    - char_to_id NIE istnieje — to nie jest tokenizer znakowy.
    """

    def __init__(self):
        self.vocab: dict[int, bytes] = {
            i: bytes([i]) for i in range(256)
        }
        self.merges: dict[int, tuple[int, int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ---------- trening ----------

    def fit(self, text: str, vocab_size: int) -> list[int]:
        if vocab_size < 256:
            raise ValueError(
                f"vocab_size must be >= 256 for byte-level BPE, got {vocab_size}"
            )
        tokens = list(text.encode("utf-8"))
        return self.train(tokens, vocab_size)

    def train(self, tokens: list[int], vocab_size: int) -> list[int]:
        if vocab_size < 256:
            raise ValueError(
                f"vocab_size must be >= 256 for byte-level BPE, got {vocab_size}"
            )
        if len(self.vocab) > 256:
            raise RuntimeError(
                "This tokenizer is already trained. "
                "Create a new BPETokenizer() to train again."
            )

        while len(self.vocab) < vocab_size:
            stats = get_pair_stats(tokens)
            if not stats:
                break

            best_pair = max(stats, key=stats.get)
            new_id = len(self.vocab)

            self.merges[new_id] = best_pair
            self.vocab[new_id] = (
                self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            )

            tokens = merge_pair(tokens, best_pair, new_id)

        return tokens

    # ---------- kodowanie / dekodowanie ----------

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))

        # Aplikuj merge'e w kolejności nauki.
        for new_id, pair in self.merges.items():
            tokens = merge_pair(tokens, pair, new_id)

        return tokens

    def decode(self, tokens: list[int]) -> str:
        data = b"".join(self.vocab[t] for t in tokens)
        return data.decode("utf-8", errors="replace")

    # ---------- serializacja ----------

    def save(self) -> dict:
        return {
            "type": "bpe",
            "merges": [
                [new_id, a, b]
                for new_id, (a, b) in self.merges.items()
            ],
        }

    @classmethod
    def load(cls, data: dict) -> "BPETokenizer":
        tokenizer = cls()
        for new_id, a, b in data["merges"]:
            tokenizer.merges[new_id] = (a, b)
            tokenizer.vocab[new_id] = (
                tokenizer.vocab[a] + tokenizer.vocab[b]
            )
        return tokenizer
