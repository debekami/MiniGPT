from __future__ import annotations

from array import array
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
        self.ranks: dict[tuple[int, int], int] = {}
        self._merge_pairs: list[tuple[int, int] | None] = []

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
            self.ranks[best_pair] = new_id
            while len(self._merge_pairs) <= new_id:
                self._merge_pairs.append(None)
            self._merge_pairs[new_id] = best_pair
            self.vocab[new_id] = (
                self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            )

            tokens = merge_pair(tokens, best_pair, new_id)

        return tokens

    # ---------- kodowanie / dekodowanie ----------

    def encode_word(self, word_bytes: list[int]) -> list[int]:
        """Apply merge passes in learned order, updating only changed neighbors.

        The compact rank buckets avoid a Python heap entry per candidate. At
        most O(input length) candidate records are appended over the run.
        """
        size = len(word_bytes)
        if size < 2 or not self.merges:
            return word_bytes.copy()
        if len(self._merge_pairs) != max(self.merges) + 1:
            self._merge_pairs = [None] * (max(self.merges) + 1)
            for new_id, pair in self.merges.items():
                self._merge_pairs[new_id] = pair
        # Merge ids are contiguous and monotonically learned. Legacy files
        # already serialize them in this order; reject malformed order rather
        # than silently diverging from the historical reference.
        if any(pair is None for pair in self._merge_pairs[256:]):
            raise ValueError("BPE merge ids must be contiguous")

        # Doubly-linked live token sequence, indexed by original byte offset.
        prev = array("i", range(-1, size - 1))
        nxt = array("i", range(1, size + 1))
        nxt[-1] = -1
        values = array("I", word_bytes)

        rank_count = len(self._merge_pairs)
        heads = array("i", [-1]) * rank_count
        tails = array("i", [-1]) * rank_count
        # Candidate records are stored in packed arrays (position, next).
        candidate_pos = array("i")
        candidate_next = array("i")

        def enqueue(left: int) -> None:
            if left < 0:
                return
            right = nxt[left]
            if right < 0:
                return
            rank = self.ranks.get((values[left], values[right]))
            if rank is None:
                return
            record = len(candidate_pos)
            candidate_pos.append(left)
            candidate_next.append(-1)
            if heads[rank] < 0:
                heads[rank] = record
            else:
                candidate_next[tails[rank]] = record
            tails[rank] = record

        for i in range(size - 1):
            enqueue(i)

        for rank in range(256, rank_count):
            pair = self._merge_pairs[rank]
            assert pair is not None
            record = heads[rank]
            while record >= 0:
                left = candidate_pos[record]
                record = candidate_next[record]
                right = nxt[left]
                if right < 0 or values[left] != pair[0] or values[right] != pair[1]:
                    continue
                after = nxt[right]
                values[left] = rank
                nxt[left] = after
                if after >= 0:
                    prev[after] = left
                prev[right] = -1
                nxt[right] = -1
                # With learned ids, a newly formed pair must have a later
                # rank: its left or right member may be this newly made id.
                enqueue(prev[left])
                enqueue(left)

        result: list[int] = []
        node = 0
        while node >= 0:
            result.append(values[node])
            node = nxt[node]
        return result

    def encode(self, text: str) -> list[int]:
        return self.encode_word(list(text.encode("utf-8")))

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
        tokenizer.ranks = {
            pair: new_id for new_id, pair in tokenizer.merges.items()
        }
        tokenizer._merge_pairs = [None] * (max(tokenizer.merges, default=255) + 1)
        for new_id, pair in tokenizer.merges.items():
            tokenizer._merge_pairs[new_id] = pair
        return tokenizer
