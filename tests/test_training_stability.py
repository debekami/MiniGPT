"""Clipping, LR schedule, weight decay and NaN guard. No model is trained."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import train_model
from minigpt.autograd import xp as backend
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.tensor_optim import AdamW, clip_grad_norm, warmup_cosine
from minigpt.models.gpt import GPT
from minigpt.tokenizer.character import Tokenizer
from minigpt.training.gpt_trainer import GPTTrainer


def make_model():
    return GPT(vocab_size=8, context_length=4, embedding_dim=4, num_heads=2,
               num_layers=1)


def with_grad(data, grad):
    tensor = Tensor(np.asarray(data, dtype=np.float32))
    tensor.grad = np.asarray(grad, dtype=np.float32)
    return tensor


class StabilityTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)

    def test_clipping_scales_the_global_norm(self):
        a, b = with_grad([0.0], [3.0]), with_grad([[0.0]], [[4.0]])
        self.assertAlmostEqual(float(clip_grad_norm([a, b], 1.0)), 5.0, places=5)
        self.assertAlmostEqual(float(a.grad[0]), 0.6, places=5)
        self.assertAlmostEqual(float(b.grad[0, 0]), 0.8, places=5)
        self.assertEqual(a.grad.dtype, np.float32)

        small = with_grad([0.0], [0.5])
        clip_grad_norm([small], 1.0)
        self.assertEqual(float(small.grad[0]), 0.5)
        with self.assertRaises(ValueError):
            clip_grad_norm([small], 0.0)

    def test_warmup_then_cosine(self):
        rates = [warmup_cosine(s, 100, 1.0, 10) for s in range(120)]
        self.assertAlmostEqual(rates[0], 0.1)
        self.assertAlmostEqual(max(rates), 1.0)
        self.assertEqual(rates.index(max(rates)), 9)
        self.assertTrue(all(x >= y for x, y in zip(rates[10:], rates[11:])))
        self.assertAlmostEqual(rates[100], 0.1)
        self.assertAlmostEqual(rates[119], 0.1)
        self.assertEqual(warmup_cosine(0, 5, 1.0, 0), 1.0)

    def test_weight_decay_covers_only_linear_weights(self):
        model = make_model()
        mask = model.weight_decay_mask()
        # 4 attention + 2 feed-forward + lm_head
        self.assertEqual(sum(mask), 7)
        self.assertFalse(mask[0] or mask[1])

        a, b = with_grad([1.0], [0.0]), with_grad([1.0], [0.0])
        optimizer = AdamW([a, b], learning_rate=0.1, weight_decay=0.1,
                          decay_mask=[True, False])
        optimizer.step()
        self.assertAlmostEqual(float(a.data[0]), 0.99, places=6)
        self.assertEqual(float(b.data[0]), 1.0)
        with self.assertRaises(ValueError):
            optimizer.set_decay_mask([True])

    def test_in_place_adamw_matches_the_textbook_formula(self):
        rng = np.random.default_rng(0)
        start = rng.normal(size=(5, 3)).astype(np.float32)
        parameter = Tensor(start.copy())
        optimizer = AdamW([parameter], learning_rate=0.01)
        x, m, v = start.astype(np.float64), 0.0, 0.0
        for t in range(1, 21):
            g = rng.normal(size=(5, 3)).astype(np.float32)
            parameter.grad = g.copy()
            optimizer.step()
            np.testing.assert_array_equal(parameter.grad, g)
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g.astype(np.float64) ** 2
            x = x * (1 - 0.01 * 0.01)
            x -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        np.testing.assert_allclose(parameter.data, x, rtol=1e-4, atol=1e-5)

        state = optimizer.state_dict()
        saved = state["m"][0].copy()
        optimizer.load_state_dict(state)
        optimizer.step()
        np.testing.assert_array_equal(state["m"][0], saved)

    def test_unvalidated_loss_is_identical(self):
        data = np.random.default_rng(0).normal(size=(2, 4, 8)).astype(np.float32)
        targets = np.arange(8).reshape(2, 4)
        results = []
        for validate in (True, False):
            logits = Tensor(data.copy())
            loss = sparse_cross_entropy(logits, targets, validate=validate)
            loss.backward()
            results.append((float(loss.data), logits.grad))
        self.assertEqual(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        with self.assertRaises(ValueError):
            sparse_cross_entropy(Tensor(data), targets,
                                 mask=np.zeros((2, 4)), validate=False)

    def test_nan_stops_before_the_checkpoint_is_overwritten(self):
        for loss, norm in ((float("nan"), 1.0), (1.0, float("inf"))):
            model = make_model()
            trainer = GPTTrainer(model, AdamW(model.parameters()))

            def step(*args, **kwargs):
                trainer.last_grad_norm = np.float32(norm)
                return np.float32(loss), 1, 4

            batches = [(np.zeros((1, 4), int), np.zeros((1, 4), int))] * 4
            for options in ({"save_every": 2}, {"log_every": 2}, {}):
                with (
                    self.subTest(loss=loss, norm=norm, options=options),
                    tempfile.TemporaryDirectory() as path,
                    mock.patch.object(trainer, "train_step", step),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaises(FloatingPointError):
                        trainer.fit(batches, epochs=1, validation_loader=batches,
                                    tokenizer=Tokenizer(), checkpoint_path=path,
                                    resume_checkpoint_path=path, **options)
                    self.assertEqual(list(Path(path).iterdir()), [])

    def test_schedule_sets_the_rate_before_each_step(self):
        model = make_model()
        trainer = GPTTrainer(model, AdamW(model.parameters()))
        rates = []

        def step(*args, **kwargs):
            rates.append(trainer.optimizer.learning_rate)
            trainer.optimizer.t += 1
            return np.float32(1.0), 1, 4

        batches = [(np.zeros((1, 4), int), np.zeros((1, 4), int))] * 3
        with mock.patch.object(trainer, "train_step", step):
            trainer.fit(batches, epochs=2, verbose=False,
                        lr_schedule=lambda t: 0.1 * (t + 1))
        np.testing.assert_allclose(rates, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    def test_interrupted_plan_is_finished_not_restarted(self):
        with mock.patch.multiple(train_model, EPOCHS=3):
            plan, epochs = train_model.resolve_lr_plan({}, 1000, 100)
            self.assertEqual((plan["start_step"], plan["total_steps"], epochs),
                             (1000, 300, 3))
            progress = {"lr_plan": plan}
            # Step 140 of the plan: 60 left in epoch 2, plus epoch 3.
            self.assertEqual(train_model.resolve_lr_plan(progress, 1140, 100),
                             (plan, 2))
            self.assertEqual(train_model.resolve_lr_plan(progress, 1200, 100),
                             (plan, 1))
            # Finished, or a different batch split: a new plan.
            for step, batches in ((1300, 100), (1140, 90)):
                new, epochs = train_model.resolve_lr_plan(progress, step, batches)
                self.assertEqual((new["start_step"], epochs), (step, 3))

    def test_schedule_uses_configured_peak(self):
        plan = {"start_step": 1000, "total_steps": 300, "batches_per_epoch": 100}
        with mock.patch.multiple(train_model, LEARNING_RATE=0.01):
            schedule = train_model.make_lr_schedule(plan)
            self.assertAlmostEqual(max(map(schedule, range(1000, 1300))), 0.01)
            self.assertAlmostEqual(schedule(1300), 0.001)


if __name__ == "__main__":
    unittest.main()
