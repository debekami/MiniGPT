"""KV cache and repetition penalty. Random weights, no training."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd import xp as backend
from minigpt.autograd.grad_mode import no_grad
from minigpt.generation.generator import generate
from minigpt.generation.sampling import apply_repetition_penalty
from minigpt.models.gpt import GPT
from minigpt.runtime import GenerationConfig


class NumberTokenizer:
    vocab_size = 32

    def encode(self, text):
        return [int(part) for part in text.split()]

    def decode(self, tokens):
        return " ".join(map(str, tokens))


def make_model():
    np.random.seed(0)
    model = GPT(vocab_size=32, context_length=12, embedding_dim=16, num_heads=4,
                num_layers=2, dropout=0.1)
    # Larger weights, so that greedy choices are clear-cut.
    for parameter in model.parameters():
        parameter.data *= 3
    model.set_training(False)
    return model


class KVCacheTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)

    def test_logits_match_a_full_pass_for_any_split(self):
        model = make_model()
        tokens = np.random.default_rng(1).integers(0, 32, (2, 12))
        with no_grad():
            full = model(tokens).data
            for sizes in ([1] * 12, [5, 1, 1, 5], [12], [3, 4, 5]):
                cache, start = model.new_cache(), 0
                for size in sizes:
                    logits = model(tokens[:, start:start + size], cache).data
                    start += size
                    self.assertEqual(logits.shape, (2, 1, 32))
                    np.testing.assert_allclose(
                        logits[:, 0], full[:, start - 1], rtol=1e-4, atol=1e-4
                    )
                self.assertEqual(cache.length, 12)

    def test_generated_text_is_unchanged_even_past_the_context(self):
        model = make_model()
        for prompt in ("1", "3 1 4 1 5 9", " ".join(map(str, range(15)))):
            cached = generate(model, NumberTokenizer(), prompt, max_new_tokens=20)
            # A wrapper is not a GPT, so it takes the path without the cache.
            class Plain:
                context_length = model.context_length
                blocks = model.blocks
                set_training = staticmethod(model.set_training)

                def __call__(self, inputs):
                    return model(inputs)

            plain = generate(Plain(), NumberTokenizer(), prompt, max_new_tokens=20)
            self.assertEqual(cached, plain)

    def test_each_token_is_read_once(self):
        model = make_model()
        sizes = []
        original = model.forward

        def spy(indices, cache=None):
            sizes.append(indices.shape[1])
            return original(indices, cache)

        with mock.patch.object(model, "forward", spy):
            generate(model, NumberTokenizer(), "1 2 3 4", max_new_tokens=5)
        self.assertEqual(sizes, [4, 1, 1, 1, 1])

    def test_cache_refuses_overflow_and_gradients(self):
        model = make_model()
        cache = model.new_cache()
        with no_grad():
            model(np.zeros((1, 12), int), cache)
            with self.assertRaises(ValueError):
                model(np.zeros((1, 1), int), cache)
        with self.assertRaises(RuntimeError):
            model(np.zeros((1, 2), int), model.new_cache())


class RepetitionPenaltyTests(unittest.TestCase):
    def test_penalty_grows_with_every_use(self):
        logits = np.array([1.0, -1.0, 2.0], dtype=np.float32)
        result = apply_repetition_penalty(logits, [0, 1, 0], 1.5)
        np.testing.assert_allclose(
            result, [1 - 2 * np.log(1.5), -1 - np.log(1.5), 2.0]
        )
        np.testing.assert_array_equal(logits, [1.0, -1.0, 2.0])
        self.assertIs(apply_repetition_penalty(logits, [0], 1.0), logits)
        self.assertIs(apply_repetition_penalty(logits, [], 1.5), logits)

    def test_penalty_breaks_a_loop_and_ignores_the_prompt(self):
        class Loop:
            context_length = 50

            def set_training(self, mode):
                pass

            def __call__(self, inputs):
                logits = np.zeros((1, inputs.shape[1], 32))
                logits[..., 7] = 1.0
                return mock.Mock(data=logits)

        class WordTokenizer(NumberTokenizer):
            # Digits are exempt from the penalty, so these tokens are words.
            def decode(self, tokens):
                return " ".join(f"w{token}" for token in tokens)

        def answer(penalty):
            text = generate(Loop(), WordTokenizer(), "7 7 7 7 7 7", max_new_tokens=6,
                            repetition_penalty=penalty)
            return text.split()[6:]

        self.assertEqual(answer(1.0), ["w7"] * 6)
        penalized = answer(1.5)
        self.assertEqual(penalized[0], "w7")
        self.assertGreater(len(set(penalized)), 1)

    def test_invalid_penalty_is_rejected(self):
        for value in (0.5, float("nan"), float("inf"), True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    GenerationConfig(repetition_penalty=value)
                with self.assertRaises(ValueError):
                    generate(make_model(), NumberTokenizer(), "1",
                             repetition_penalty=value)


if __name__ == "__main__":
    unittest.main()
