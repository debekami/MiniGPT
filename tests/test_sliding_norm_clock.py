import tempfile
import unittest
from datetime import datetime
from unittest import mock

import numpy as np

from minigpt.autograd.amp import autocast
from minigpt.autograd.grad_mode import no_grad
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.tensor_optim import AdamW
from minigpt.data.clock_sft import clock_answer, clock_rows
from minigpt.generation.generator import generate
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint, save_checkpoint
from minigpt.tokenizer.character import Tokenizer
from minigpt.tools.calculator import complete_call, split_tool_output, strip_calls
from minigpt.tools.clock import clock_value
from minigpt.training.data_parallel import DataParallel
from minigpt.training.gpt_trainer import GPTTrainer
from minigpt.transformer.feed_forward import swiglu_hidden_dim
from minigpt.transformer.kv_cache import KVCache

MODERN = {"positional": "rope", "norm": "rmsnorm", "feed_forward": "swiglu"}
NOW = datetime(2026, 12, 11, 9, 5)  # noqa: DTZ001 - a Friday


def finite_difference_check(test, make_output, arrays, places=6):
    shape = make_output([Tensor(a.copy()) for a in arrays]).data.shape
    upstream = np.random.default_rng(9).normal(size=shape)
    tensors = [Tensor(a.copy()) for a in arrays]
    (make_output(tensors) * upstream).sum().backward()
    for which, tensor in enumerate(tensors):
        for index in np.ndindex(arrays[which].shape):
            sides = []
            for step in (1e-6, -1e-6):
                moved = [a.copy() for a in arrays]
                moved[which][index] += step
                sides.append(float(np.sum(
                    make_output([Tensor(a) for a in moved]).data * upstream
                )))
            numeric = (sides[0] - sides[1]) / 2e-6
            test.assertAlmostEqual(float(tensor.grad[index]), numeric, places=places)


class NormAndGateTests(unittest.TestCase):
    def test_rms_norm_gradient(self):
        rng = np.random.default_rng(1)
        arrays = [rng.normal(size=(2, 3, 5)), rng.normal(size=5)]

        finite_difference_check(self, lambda t: t[0].rms_norm(t[1]), arrays)

    def test_rms_norm_has_unit_root_mean_square(self):
        x = Tensor(np.random.default_rng(2).normal(size=(4, 8)) * 7)
        out = x.rms_norm(Tensor(np.ones(8)))
        np.testing.assert_allclose(np.sqrt((out.data ** 2).mean(-1)), 1, atol=1e-4)

    def test_swiglu_gradient_and_value(self):
        rng = np.random.default_rng(3)
        data = rng.normal(size=(2, 3, 8))
        a, b = data[..., :4], data[..., 4:]
        expected = a / (1 + np.exp(-a)) * b
        np.testing.assert_allclose(Tensor(data).swiglu().data, expected, atol=1e-12)
        finite_difference_check(self, lambda t: t[0].swiglu(), [data])

    def test_swiglu_keeps_the_weight_count_close(self):
        self.assertEqual(swiglu_hidden_dim(512), 1408)
        np.random.seed(0)
        gelu = GPT(64, 16, 96, 4, 2)
        np.random.seed(0)
        modern = GPT(64, 16, 96, 4, 2, **MODERN)
        count = [sum(p.data.size for p in m.parameters()) for m in (gelu, modern)]
        self.assertLess(abs(count[1] - count[0]) / count[0], 0.1)
        with self.assertRaises(ValueError):
            GPT(64, 16, 96, 4, 2, norm="batchnorm")
        with self.assertRaises(ValueError):
            GPT(64, 16, 96, 4, 2, feed_forward="relu")

    def test_modern_model_trains_in_mixed_precision_on_two_devices(self):
        np.random.seed(0)
        model = GPT(13, 8, 16, 2, 2, **MODERN)
        trainer = GPTTrainer(
            model, AdamW(model.parameters(), learning_rate=0.01),
            data_parallel=DataParallel(model, 2), mixed_precision=True,
            grad_accumulation_steps=2,
        )
        rng = np.random.default_rng(4)
        inputs = rng.integers(0, 13, size=(4, 8))
        targets = rng.integers(0, 13, size=(4, 8))
        steps = [(inputs[:2], targets[:2]), (inputs[2:], targets[2:])]
        first = trainer.accumulated_train_step(steps)[0]
        for _ in range(30):
            last = trainer.accumulated_train_step(steps)[0]
        self.assertLess(last, first * 0.7)

    def test_mixed_precision_matches_float32(self):
        np.random.seed(0)
        model = GPT(13, 8, 16, 2, 2, **MODERN)
        inputs = np.random.default_rng(5).integers(0, 13, size=(3, 8))
        targets = np.random.default_rng(6).integers(0, 13, size=(3, 8))
        losses = []
        for enabled in (False, True):
            with no_grad(), autocast(enabled):
                losses.append(float(sparse_cross_entropy(model(inputs), targets).data))
        self.assertAlmostEqual(losses[0], losses[1], places=2)

    def test_checkpoint_keeps_the_architecture(self):
        np.random.seed(0)
        model = GPT(5, 8, 16, 2, 1, **MODERN)
        tokenizer = Tokenizer()
        tokenizer.char_to_id = {c: i for i, c in enumerate("abcde")}
        tokenizer.id_to_char = dict(enumerate("abcde"))
        tokenizer.vocab_size = 5
        with tempfile.TemporaryDirectory() as path:
            save_checkpoint(model, tokenizer, path)
            loaded, _ = load_checkpoint(path)
        self.assertEqual(
            (loaded.positional, loaded.norm_type, loaded.feed_forward),
            ("rope", "rmsnorm", "swiglu"),
        )
        model.set_training(False)
        loaded.set_training(False)
        with no_grad():
            tokens = np.array([[1, 2, 3]])
            np.testing.assert_allclose(loaded(tokens).data, model(tokens).data)


class SlidingCacheTests(unittest.TestCase):
    def test_window_slides_and_compacts(self):
        cache = KVCache(1, 4)
        layer = cache.layers[0]
        for token in range(11):
            cache.make_room(1)
            keys, _values = layer.append(
                np.full((1, 1, 2), token, dtype=np.float32),
                np.zeros((1, 1, 2), dtype=np.float32),
            )
        self.assertEqual(cache.length, 4)
        self.assertEqual(cache.position, 11)
        np.testing.assert_array_equal(keys[0, :, 0], [7, 8, 9, 10])
        with self.assertRaises(ValueError):
            cache.make_room(5)

    def test_one_layer_sliding_equals_reading_the_window_again(self):
        # In one layer a key depends only on its token and position, so the
        # sliding cache must give exactly what reading the window gives.
        np.random.seed(0)
        model = GPT(30, 6, 16, 2, 1, **MODERN)
        model.set_training(False)
        tokens = list(np.random.default_rng(7).integers(0, 30, 25))
        with no_grad():
            cache = model.new_cache()
            model(np.array([tokens[:4]]), cache)
            for index in range(4, 25):
                cache.make_room(1)
                got = model(np.array([[tokens[index]]]), cache).data[0, -1]
                window = tokens[max(0, index - 5):index + 1]
                want = model(np.array([window])).data[0, -1]
                np.testing.assert_allclose(got, want, atol=1e-5)
                self.assertLessEqual(cache.length, 6)

    def test_generation_goes_past_the_context_reading_each_token_once(self):
        np.random.seed(0)
        model = GPT(10, 6, 16, 2, 2, **MODERN)

        class Digits:
            vocab_size = 10

            def encode(self, text):
                return [int(c) for c in text]

            def decode(self, ids):
                return "".join(map(str, ids))

        calls = []
        original = GPT.forward

        def counting(self, indices, cache=None):
            calls.append(np.asarray(indices).shape[1])
            return original(self, indices, cache)

        with mock.patch.object(GPT, "forward", counting):
            text = generate(model, Digits(), "1234567", max_new_tokens=20)
        self.assertEqual(len(text), 27)
        # The 7-token prompt is cut to the window (6), then one token a step.
        self.assertEqual(calls, [6] + [1] * 19)


class ClockTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(clock_value("godzina", NOW), "9:05")
        self.assertEqual(clock_value("data", NOW), "11 grudnia 2026")
        self.assertEqual(clock_value("dzień", NOW), "piątek")
        self.assertEqual(clock_value(" Dzien ", NOW), "piątek")
        self.assertEqual(clock_value("miesiąc", NOW), "grudzień")
        self.assertEqual(clock_value("rok", NOW), "2026")
        self.assertIsNone(clock_value("pogoda", NOW))

    def test_calls_go_through_the_same_tool_as_the_calculator(self):
        self.assertEqual(complete_call("Hmm <<godzina=", NOW), "9:05>>")
        self.assertEqual(complete_call("<<2 + 3=", NOW), "5>>")
        self.assertEqual(complete_call("<<pogoda=", NOW), "?>>")
        self.assertIsNotNone(complete_call("<<data="))  # the real clock
        self.assertEqual(
            strip_calls("<<godzina=9:05>>Jest 9:05."), "Jest 9:05."
        )

    def test_answers_hold_one_call_per_value_and_do_not_train_it(self):
        answer = clock_answer("Dziś jest {dzień}, {data}, godzina {godzina}.", NOW)
        self.assertEqual(
            answer,
            "<<dzień=piątek>><<data=11 grudnia 2026>><<godzina=9:05>>"
            "Dziś jest piątek, 11 grudnia 2026, godzina 9:05.",
        )
        untrained = [p for p, trained in split_tool_output(answer) if not trained]
        self.assertEqual(untrained, ["piątek>>", "11 grudnia 2026>>", "9:05>>"])
        with self.assertRaises(ValueError):
            clock_answer("Jest {pogoda}.", NOW)

    def test_rows_vary_the_moment_and_hold_out_phrasings(self):
        training, validation = clock_rows(repeats=4)
        self.assertTrue(validation)
        held = {row["prompt"] for row in validation}
        self.assertFalse(held & {row["prompt"] for row in training})
        hours = {row["answer"] for row in training if row["answer"].startswith("<<godzina=")}
        self.assertGreater(len(hours), 20)
        excluded, _ = clock_rows(excluded=["Która godzina?"], repeats=1)
        self.assertNotIn("Która godzina?", {row["prompt"] for row in excluded})


if __name__ == "__main__":
    unittest.main()
