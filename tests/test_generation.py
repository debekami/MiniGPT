import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd.grad_mode import is_grad_enabled
from minigpt.generation.generator import generate
from minigpt.generation.sampling import sample_token


class TinyTokenizer:
    def __init__(self):
        self.chars = {"a": 0, "b": 1, "c": 2}

    def encode(self, text):
        return [self.chars[char] for char in text]

    def decode(self, tokens):
        reverse = {value: key for key, value in self.chars.items()}
        return "".join(reverse[token] for token in tokens)


class TinyModel:
    context_length = 2

    def __init__(self):
        self.blocks = [SimpleNamespace(training=True), SimpleNamespace(training=False)]
        self.seen = []

    def set_training(self, mode):
        for block in self.blocks:
            block.training = mode

    def __call__(self, inputs):
        self.seen.append(inputs.copy())
        # The final timestep predicts token 1; earlier positions favor token 2.
        logits = np.zeros((1, inputs.shape[1], 3))
        logits[:, 0, 2] = 4.0
        logits[:, -1, 1] = 4.0
        return SimpleNamespace(data=logits)


class GenerationTests(unittest.TestCase):
    def test_greedy_generation_uses_last_logits_and_truncates_context(self):
        model = TinyModel()
        text = generate(model, TinyTokenizer(), "abc", max_new_tokens=2)
        self.assertEqual(text, "abcbb")
        np.testing.assert_array_equal(model.seen[0], [[1, 2]])
        np.testing.assert_array_equal(model.seen[1], [[2, 1]])
        self.assertEqual([block.training for block in model.blocks], [True, False])

    def test_zero_tokens_returns_prompt_without_forward(self):
        model = TinyModel()
        self.assertEqual(generate(model, TinyTokenizer(), "a", max_new_tokens=0), "a")
        self.assertEqual(model.seen, [])
        self.assertEqual([block.training for block in model.blocks], [True, False])

    def test_invalid_token_counts_and_empty_prompt(self):
        for count in (-1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                generate(TinyModel(), TinyTokenizer(), "a", max_new_tokens=count)
        with self.assertRaises(ValueError):
            generate(TinyModel(), TinyTokenizer(), "", max_new_tokens=0)

    def test_generation_restores_mode_and_grad_state_after_sampling_error(self):
        model = TinyModel()
        with self.assertRaises(ValueError):
            generate(model, TinyTokenizer(), "a", max_new_tokens=1, temperature=float("nan"))
        self.assertEqual([block.training for block in model.blocks], [True, False])
        self.assertTrue(is_grad_enabled())

    def test_greedy_and_positive_temperature_sampling(self):
        self.assertEqual(sample_token(np.array([1.0, 3.0, 2.0]), temperature=0), 1)
        with patch("numpy.random.choice", return_value=2) as choice:
            self.assertEqual(sample_token([0.0, 1.0, 2.0], temperature=0.5), 2)
        self.assertAlmostEqual(choice.call_args.kwargs["p"].sum(), 1.0)

    def test_top_k_excludes_tokens_outside_top_k(self):
        with patch("numpy.random.choice", return_value=1) as choice:
            sample_token([1.0, 3.0, 2.0], temperature=1.0, top_k=2)
        probabilities = choice.call_args.kwargs["p"]
        self.assertEqual(probabilities[0], 0.0)
        self.assertGreater(probabilities[1], 0.0)
        self.assertGreater(probabilities[2], 0.0)

    def test_sampling_rejects_bad_logits_temperature_and_top_k(self):
        for logits in ([], [[1.0, 2.0]], [np.nan, 0.0], [np.inf, 0.0], [-np.inf, -np.inf]):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                sample_token(logits)
        for temperature in (-1.0, np.nan, np.inf, -np.inf):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                sample_token([0.0, 1.0], temperature=temperature)
        for top_k in (0, 3, 1.5, True):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                sample_token([0.0, 1.0], top_k=top_k)

    def test_negative_infinity_masks_class_and_tiny_temperature_is_stable(self):
        with patch("numpy.random.choice", return_value=0) as choice:
            self.assertEqual(sample_token([0.0, -np.inf], temperature=1.0), 0)
            self.assertTrue(np.isfinite(choice.call_args.kwargs["p"]).all())
            self.assertEqual(choice.call_args.kwargs["p"][1], 0.0)
        with patch("numpy.random.choice", return_value=0) as choice:
            sample_token([100.0, -100.0], temperature=1e-320)
        self.assertTrue(np.isfinite(choice.call_args.kwargs["p"]).all())


if __name__ == "__main__":
    unittest.main()
