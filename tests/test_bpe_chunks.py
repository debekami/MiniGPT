"""Chunked BPE, EOS and everything that relies on EOS. No model is trained."""
import json
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd import xp as backend
from minigpt.autograd.tensor import Tensor
from minigpt.data.instruction_dataset import InstructionDataset
from minigpt.generation.generator import generate
from minigpt.tokenizer.bpe import _CHUNK_PATTERN, BPETokenizer, merge_pair

TEXT = (
    "Ala ma kota, a kot ma Alę. Zażółć gęślą jaźń! W 1945 roku kot miał "
    "kotka.\n\nKotek i kot, kotki i koty: 12, 123, 1234.\n"
) * 5


def make_tokenizer(vocab_size=300):
    tokenizer = BPETokenizer()
    tokenizer.fit_chunks(TEXT, vocab_size)
    return tokenizer


def slow_reference_merges(text, merge_count):
    """Recount every pair after every merge; same tie-break as the heap."""
    words = {
        chunk: (list(chunk.encode()), count)
        for chunk, count in Counter(_CHUNK_PATTERN.findall(text)).items()
    }
    merges = []
    while len(merges) < merge_count:
        stats = Counter()
        for word, count in words.values():
            for pair in zip(word, word[1:]):
                stats[pair] += count
        best = min(stats, key=lambda pair: (-stats[pair], pair), default=None)
        if best is None or stats[best] < 2:
            break
        new_id = 256 + len(merges)
        merges.append(best)
        words = {c: (merge_pair(w, best, new_id), n) for c, (w, n) in words.items()}
    return merges


class ChunkedBPETests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)

    def test_fast_training_matches_slow_reference(self):
        rng = random.Random(3)
        texts = [TEXT, "aaaa aaaaa aaa aaaaaaa abab ababab " * 3] + [
            "".join(rng.choice("aab ") for _ in range(400)) for _ in range(10)
        ]
        for text in texts:
            tokenizer = BPETokenizer()
            tokenizer.fit_chunks(text, 320)
            reference = slow_reference_merges(text, 320 - 257)
            self.assertEqual(list(tokenizer.merges.values()), reference)

    def test_every_text_roundtrips(self):
        tokenizer = make_tokenizer()
        rng = random.Random(7)
        alphabet = "abkot ąęż019_ \n\t.,!?<|>:½²🙂 ́\r"
        samples = ["", " ", "  x", "\n\n a", "x" * 500, "Ala ma kota"] + [
            "".join(rng.choice(alphabet) for _ in range(rng.randrange(120)))
            for _ in range(300)
        ]
        for sample in samples:
            self.assertEqual("".join(_CHUNK_PATTERN.findall(sample)), sample)
            self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_short_and_long_chunk_encoders_agree(self):
        tokenizer = make_tokenizer()
        for chunk in set(_CHUNK_PATTERN.findall(TEXT + " kotkotkotkotkot aaaaa")):
            self.assertEqual(
                list(tokenizer._encode_chunk(chunk)),
                tokenizer.encode_word(list(chunk.encode())),
            )

    def test_eos_is_last_never_encoded_and_decodes_to_nothing(self):
        tokenizer = make_tokenizer()
        self.assertEqual(tokenizer.eos_id, tokenizer.vocab_size - 1)
        self.assertNotIn(tokenizer.eos_id, tokenizer.encode(TEXT))
        self.assertEqual(tokenizer.decode([65, tokenizer.eos_id, 66]), "AB")

    def test_save_load(self):
        tokenizer = make_tokenizer()
        restored = BPETokenizer.load(json.loads(json.dumps(tokenizer.save())))
        self.assertEqual(restored.save(), tokenizer.save())
        self.assertEqual(restored.encode(TEXT), tokenizer.encode(TEXT))
        self.assertEqual(restored.vocab_size, tokenizer.vocab_size)
        with self.assertRaises(ValueError):
            BPETokenizer.load({**tokenizer.save(), "eos_id": 5})

    def test_legacy_format_is_unchanged(self):
        legacy = BPETokenizer()
        legacy.fit("abababab abcabc", 260)
        self.assertEqual(set(legacy.save()), {"type", "merges"})
        restored = BPETokenizer.load(legacy.save())
        self.assertIsNone(restored.eos_id)
        self.assertFalse(restored.split_chunks)

    def test_prompt_and_answer_encode_the_same_apart_and_together(self):
        tokenizer = make_tokenizer()
        prompt, answer = "<|user|>: Kto?\n<|assistant|>:", " Ala ma kota."
        following = "\n<|user|>: Co?"
        self.assertEqual(
            tokenizer.encode(prompt + answer + following),
            tokenizer.encode(prompt) + tokenizer.encode(answer)
            + tokenizer.encode(following),
        )


class EosUsageTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)

    def test_generation_stops_at_eos(self):
        tokenizer = make_tokenizer()
        script = [65, 66, tokenizer.eos_id, 67]

        class Model:
            context_length = 16
            blocks = ()
            calls = 0

            def set_training(self, mode):
                pass

            def __call__(self, inputs):
                logits = np.zeros((1, inputs.shape[1], tokenizer.vocab_size))
                logits[0, -1, script[self.calls]] = 1
                self.calls += 1
                return Tensor(logits)

        model = Model()
        self.assertEqual(generate(model, tokenizer, "x", max_new_tokens=4), "xAB")
        self.assertEqual(model.calls, 3)

    def test_sft_answer_ends_with_a_trained_eos(self):
        tokenizer = make_tokenizer()
        rows = [{"prompt": "Kto?", "answer": "Ala."}]
        (inputs, targets, mask), = InstructionDataset(rows, tokenizer, 128).samples
        answer = targets[mask == 1].tolist()
        self.assertEqual(answer, tokenizer.encode(" Ala.") + [tokenizer.eos_id])


if __name__ == "__main__":
    unittest.main()
