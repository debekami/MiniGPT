from __future__ import annotations

import heapq
import re
from array import array
from collections import Counter

# GPT-2 style chunks: a word, number or punctuation run with its leading
# space. Every character belongs to exactly one chunk, so joining the chunks
# gives the text back. Merges never cross a chunk boundary.
_CHUNK_PATTERN = re.compile(
    r" ?[^\W\d_]+| ?\d+| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+"
)
# The same, but every digit stands alone, which makes arithmetic learnable.
_SINGLE_DIGIT_PATTERN = re.compile(
    _CHUNK_PATTERN.pattern.replace(r" ?\d+", r" ?\d")
)
_MAX_CACHED_CHUNKS = 1_000_000
_MAX_SIMPLE_CHUNK_BYTES = 64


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
        # Set by fit_chunks(); tokenizers saved before that keep both off.
        self.split_chunks = False
        self.eos_id: int | None = None
        self.single_digits = False
        # Whole-token strings such as "<|user|>" (minigpt.tokenizer.special):
        # encode() maps them to their ids, decode() writes them back.
        self.special_tokens: dict[str, int] = {}
        self._special_pattern = None
        self._chunk_cache: dict[str, tuple[int, ...]] = {}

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

    def fit_chunks(self, texts, vocab_size: int) -> None:
        """Train on chunk counts and reserve the last id for end-of-text.

        Counting each distinct chunk once and updating only the chunks touched
        by a merge is what makes a vocabulary of thousands practical.
        ``texts`` is a string or an iterable of documents.
        """
        if vocab_size < 257:
            raise ValueError("vocab_size must be >= 257 (256 bytes + EOS)")
        if len(self.vocab) > 256:
            raise RuntimeError(
                "This tokenizer is already trained. "
                "Create a new BPETokenizer() to train again."
            )

        chunk_counts: Counter[str] = Counter()
        for text in [texts] if isinstance(texts, str) else texts:
            chunk_counts.update(_CHUNK_PATTERN.findall(text))

        words: list[list[int]] = []
        counts: list[int] = []
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = {}
        for chunk, count in chunk_counts.items():
            word = list(chunk.encode("utf-8"))
            # Very long runs (rulers, padding) are not worth learning from.
            if not 2 <= len(word) <= 256:
                continue
            index = len(words)
            words.append(word)
            counts.append(count)
            for pair in zip(word, word[1:]):
                pair_counts[pair] += count
                pair_words.setdefault(pair, set()).add(index)

        # Entries can be outdated; they are checked when popped.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        while len(self.vocab) < vocab_size - 1 and heap:
            negative_count, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current != -negative_count:
                if current > 0:
                    heapq.heappush(heap, (-current, pair))
                continue
            if current < 2:
                break

            new_id = len(self.vocab)
            self.merges[new_id] = pair
            self.ranks[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

            increased = set()
            for index in pair_words.pop(pair):
                old = words[index]
                new = merge_pair(old, pair, new_id)
                if len(new) == len(old):
                    continue
                count = counts[index]
                for item in zip(old, old[1:]):
                    pair_counts[item] -= count
                for item in zip(new, new[1:]):
                    pair_counts[item] += count
                    if new_id in item:
                        pair_words.setdefault(item, set()).add(index)
                        increased.add(item)
                words[index] = new
            pair_counts.pop(pair, None)
            for item in increased:
                heapq.heappush(heap, (-pair_counts[item], item))

        self._merge_pairs = [None] * 256 + list(self.merges.values())
        self.split_chunks = True
        self._set_eos(len(self.vocab))

    def use_single_digits(self) -> None:
        """Encode every digit as its own token from now on.

        The vocabulary stays the same, so a trained model keeps working.
        """
        if not self.split_chunks:
            raise ValueError("Single digits need a tokenizer trained on chunks")
        self.single_digits = True
        self._chunk_cache.clear()

    def _set_eos(self, eos_id: int) -> None:
        if eos_id != len(self.vocab):
            raise ValueError("EOS must be the last id in the vocabulary")
        self.eos_id = eos_id
        # Decodes to nothing and, having no merge, is never made by encode().
        self.vocab[eos_id] = b""

    def add_special_tokens(self, names, multiple: int = 1) -> None:
        """Append special tokens after the last id (after EOS).

        Merges and existing ids stay as they are, so text tokenized before
        (a prepared corpus) keeps its meaning. With ``multiple`` spare
        tokens are added until the vocabulary size is a multiple of it.
        """
        from minigpt.tokenizer.special import reserved_token

        names = [name for name in names if name not in self.special_tokens]
        spare = 0
        while (len(self.vocab) + len(names)) % multiple:
            names.append(reserved_token(spare))
            spare += 1
        for name in names:
            if not name.startswith("<|") or not name.endswith("|>"):
                raise ValueError(f"Special tokens look like <|name|>, got {name!r}")
            token_id = len(self.vocab)
            self.vocab[token_id] = name.encode("utf-8")
            self.special_tokens[name] = token_id
        self._compile_specials()

    def _compile_specials(self) -> None:
        self._special_pattern = (
            re.compile("(" + "|".join(
                re.escape(name)
                for name in sorted(self.special_tokens, key=len, reverse=True)
            ) + ")")
            if self.special_tokens else None
        )

    def without_special_tokens(self) -> BPETokenizer:
        """A copy as it was before add_special_tokens()."""
        data = self.save()
        data.pop("special_tokens", None)
        return type(self).load(data)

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

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        tokens = list(chunk.encode("utf-8"))
        if len(tokens) > _MAX_SIMPLE_CHUNK_BYTES:
            return tuple(self.encode_word(tokens))
        ranks = self.ranks
        while len(tokens) > 1:
            best = min(
                (ranks[pair] for pair in zip(tokens, tokens[1:]) if pair in ranks),
                default=None,
            )
            if best is None:
                break
            tokens = merge_pair(tokens, self.merges[best], best)
        return tuple(tokens)

    def encode(self, text: str) -> list[int]:
        if self._special_pattern is not None:
            result: list[int] = []
            for index, part in enumerate(self._special_pattern.split(text)):
                if index % 2:
                    result.append(self.special_tokens[part])
                elif part:
                    result.extend(self._encode_text(part))
            return result
        return self._encode_text(text)

    def _encode_text(self, text: str) -> list[int]:
        if not self.split_chunks:
            return self.encode_word(list(text.encode("utf-8")))

        cache = self._chunk_cache
        result: list[int] = []
        pattern = _SINGLE_DIGIT_PATTERN if self.single_digits else _CHUNK_PATTERN
        for chunk in pattern.findall(text):
            tokens = cache.get(chunk)
            if tokens is None:
                tokens = self._encode_chunk(chunk)
                if len(cache) < _MAX_CACHED_CHUNKS:
                    cache[chunk] = tokens
            result.extend(tokens)
        return result

    def decode(self, tokens: list[int]) -> str:
        data = b"".join(self.vocab[t] for t in tokens)
        return data.decode("utf-8", errors="replace")

    # ---------- serializacja ----------

    def save(self) -> dict:
        data = {
            "type": "bpe",
            "merges": [
                [new_id, a, b]
                for new_id, (a, b) in self.merges.items()
            ],
        }
        if self.split_chunks:
            data["split"] = "chunks"
        if self.single_digits:
            data["digits"] = "single"
        if self.eos_id is not None:
            data["eos_id"] = self.eos_id
        if self.special_tokens:
            data["special_tokens"] = dict(self.special_tokens)
        return data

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
        split = data.get("split")
        if split not in (None, "chunks"):
            raise ValueError(f"Unsupported BPE split: {split!r}")
        tokenizer.split_chunks = split == "chunks"
        digits = data.get("digits")
        if digits not in (None, "single"):
            raise ValueError(f"Unsupported BPE digits: {digits!r}")
        if digits == "single":
            tokenizer.use_single_digits()
        if data.get("eos_id") is not None:
            tokenizer._set_eos(data["eos_id"])
        specials = data.get("special_tokens") or {}
        for name, token_id in sorted(specials.items(), key=lambda item: item[1]):
            if token_id != len(tokenizer.vocab):
                raise ValueError("Special tokens must follow the last id")
            tokenizer.vocab[token_id] = name.encode("utf-8")
            tokenizer.special_tokens[name] = token_id
        tokenizer._compile_specials()
        return tokenizer
