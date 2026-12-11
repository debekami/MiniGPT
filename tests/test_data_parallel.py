import contextlib
import copy
import io
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.autograd import xp as backend
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.tensor_optim import AdamW
from minigpt.data.instruction_dataset import InstructionDataLoader
from minigpt.models.gpt import GPT
from minigpt.training.data_parallel import DataParallel, _shard_rows
from minigpt.training.gpt_trainer import GPTTrainer

VOCAB = 13
CONTEXT = 8


def make_model(seed=0):
    np.random.seed(seed)
    return GPT(VOCAB, CONTEXT, embedding_dim=16, num_heads=2, num_layers=2)


def make_batch(rows, seed=1, with_mask=True):
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, VOCAB, size=(rows, CONTEXT))
    targets = rng.integers(0, VOCAB, size=(rows, CONTEXT))
    if not with_mask:
        return inputs, targets, None
    # Different numbers of trained tokens per row, padding at the end.
    mask = np.zeros((rows, CONTEXT), dtype=np.float32)
    for row in range(rows):
        start = row % 3
        mask[row, start : start + 2 + row % 4] = 1
    return inputs, targets, mask


def compared_parameters(model):
    """All parameters except the attention key biases.

    Adding a constant to every key does not change the softmax, so the true
    gradient of a key bias is zero and what is computed is rounding noise
    (~1e-10). AdamW divides by that noise, so the two runs move these
    biases in different random directions. It means nothing for training.
    """
    skipped = {id(block.attention.key.bias) for block in model.blocks}
    return [p for p in model.parameters() if id(p) not in skipped]


def full_batch_gradients(model, inputs, targets, mask):
    for parameter in model.parameters():
        parameter.zero_grad()
    model.set_training(True)
    loss = sparse_cross_entropy(model(inputs), targets, mask=mask)
    loss.backward()
    return float(loss.data), [p.grad.copy() for p in model.parameters()]


class ShardTests(unittest.TestCase):
    def test_rows_are_split_evenly_and_completely(self):
        self.assertEqual(_shard_rows(4, 2), [slice(0, 2), slice(2, 4)])
        self.assertEqual(_shard_rows(1, 2), [slice(0, 0), slice(0, 1)])
        for rows in range(9):
            for devices in (2, 3):
                shards = _shard_rows(rows, devices)
                covered = sum(s.stop - s.start for s in shards)
                self.assertEqual(covered, rows)
                self.assertEqual(shards[0].start, 0)
                self.assertEqual(shards[-1].stop, rows)


class DataParallelCpuTests(unittest.TestCase):
    """Two "devices" on the CPU: the arithmetic is the same as on two GPUs."""

    def setUp(self):
        backend.set_gpu(False)

    def assert_gradients_match(self, rows, with_mask, devices=2):
        model = make_model()
        reference = copy.deepcopy(model)
        inputs, targets, mask = make_batch(rows, with_mask=with_mask)
        expected_loss, expected = full_batch_gradients(
            reference, inputs, targets, mask
        )

        parallel = DataParallel(model, devices)
        for parameter in model.parameters():
            parameter.zero_grad()
        loss, _correct, count = parallel.forward_backward(
            inputs, targets, mask, validate=True
        )

        self.assertAlmostEqual(float(loss), expected_loss, places=5)
        expected_count = targets.size if mask is None else float(mask.sum())
        self.assertEqual(count, expected_count)
        for got, want in zip((p.grad for p in model.parameters()), expected):
            # Shards drop untrained columns; float32 then sums in another order.
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)

    def test_gradients_equal_one_device_with_uneven_masks(self):
        self.assert_gradients_match(rows=6, with_mask=True)

    def test_gradients_equal_one_device_without_mask(self):
        self.assert_gradients_match(rows=4, with_mask=False)

    def test_odd_batch_and_three_devices(self):
        self.assert_gradients_match(rows=5, with_mask=True, devices=3)

    def test_batch_smaller_than_device_count(self):
        self.assert_gradients_match(rows=1, with_mask=True)

    def test_shard_without_trained_tokens_is_skipped(self):
        model = make_model()
        reference = copy.deepcopy(model)
        inputs, targets, mask = make_batch(4)
        mask[2:] = 0  # the second device gets nothing to learn
        _, expected = full_batch_gradients(reference, inputs, targets, mask)

        parallel = DataParallel(model, 2)
        for parameter in model.parameters():
            parameter.zero_grad()
        parallel.forward_backward(inputs, targets, mask)
        for got, want in zip((p.grad for p in model.parameters()), expected):
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)

    def test_batch_without_trained_tokens_is_rejected(self):
        parallel = DataParallel(make_model(), 2)
        inputs, targets, mask = make_batch(4)
        with self.assertRaisesRegex(ValueError, "no active tokens"):
            parallel.forward_backward(inputs, targets, np.zeros_like(mask))

    def test_train_step_matches_single_device_and_syncs_replicas(self):
        single_model = make_model()
        parallel_model = copy.deepcopy(single_model)
        single = GPTTrainer(
            single_model, AdamW(single_model.parameters(), 1e-2), max_grad_norm=0.5
        )
        parallel = GPTTrainer(
            parallel_model,
            AdamW(parallel_model.parameters(), 1e-2),
            max_grad_norm=0.5,
            data_parallel=DataParallel(parallel_model, 2),
        )
        for seed in range(3):
            inputs, targets, mask = make_batch(6, seed=seed)
            expected = single.train_step(inputs, targets, target_mask=mask)
            got = parallel.train_step(inputs, targets, target_mask=mask)
            self.assertAlmostEqual(got[0], expected[0], places=5)
            self.assertEqual(got[1:], expected[1:])
            self.assertAlmostEqual(
                float(parallel.last_grad_norm),
                float(single.last_grad_norm),
                places=4,
            )

        for got, want in zip(
            compared_parameters(parallel_model), compared_parameters(single_model)
        ):
            np.testing.assert_allclose(got.data, want.data, rtol=1e-4, atol=1e-5)
        replica = parallel.data_parallel.replicas[1]
        for copy_, original in zip(replica.parameters(), parallel_model.parameters()):
            np.testing.assert_array_equal(copy_.data, original.data)

    def test_fit_matches_single_device(self):
        rows = [make_batch(1, seed=seed) for seed in range(8)]
        samples = [(x[0], y[0], m[0]) for x, y, m in rows]

        class Dataset:
            def __len__(self):
                return len(samples)

            def __getitem__(self, index):
                return samples[index]

        def train(data_parallel):
            model = make_model()
            optimizer = AdamW(model.parameters(), 1e-2)
            trainer = GPTTrainer(
                model,
                optimizer,
                max_grad_norm=1.0,
                data_parallel=DataParallel(model, 2) if data_parallel else None,
            )
            loader = InstructionDataLoader(Dataset(), 4, shuffle=False)
            with contextlib.redirect_stdout(io.StringIO()):
                history = trainer.fit(loader, epochs=2, validation_loader=loader)
            return model, history

        single_model, single_history = train(False)
        parallel_model, parallel_history = train(True)
        np.testing.assert_allclose(
            parallel_history["loss"], single_history["loss"], rtol=1e-4
        )
        np.testing.assert_allclose(
            parallel_history["val_loss"], single_history["val_loss"], rtol=1e-4
        )
        for got, want in zip(
            compared_parameters(parallel_model), compared_parameters(single_model)
        ):
            np.testing.assert_allclose(got.data, want.data, rtol=1e-4, atol=1e-6)

    def test_fit_copies_weights_changed_after_creation(self):
        model = make_model()
        parallel = DataParallel(model, 2)
        model.parameters()[0].data += 1.0  # e.g. a checkpoint loaded later
        trainer = GPTTrainer(
            model, AdamW(model.parameters(), 0.0), data_parallel=parallel
        )
        inputs, targets, mask = make_batch(4)

        class Loader:
            def __len__(self):
                return 1

            def __iter__(self):
                yield inputs, targets, mask

        with contextlib.redirect_stdout(io.StringIO()):
            trainer.fit(Loader(), epochs=1)
        np.testing.assert_array_equal(
            parallel.replicas[1].parameters()[0].data, model.parameters()[0].data
        )

    def test_rejects_invalid_setup(self):
        model = make_model()
        with self.assertRaises(ValueError):
            DataParallel(model, 1)
        with self.assertRaises(TypeError):
            DataParallel(model, 2.0)
        with self.assertRaises(ValueError):
            GPTTrainer(
                make_model(),
                AdamW(model.parameters()),
                data_parallel=DataParallel(model, 2),
            )


def _visible_gpus():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount()
    except (ImportError, RuntimeError):
        return 0


@unittest.skipUnless(_visible_gpus() >= 2, "needs 2 GPUs (e.g. Kaggle GPU T4 x2)")
class DataParallelGpuTests(unittest.TestCase):
    """Run on Kaggle: pytest tests/test_data_parallel.py -q"""

    def setUp(self):
        backend.set_gpu(True)

    def tearDown(self):
        backend.set_gpu(False)

    def test_two_gpus_make_the_same_steps_as_one(self):
        single_model = make_model()
        parallel_model = make_model()
        single = GPTTrainer(single_model, AdamW(single_model.parameters(), 1e-2), 0.5)
        parallel = GPTTrainer(
            parallel_model,
            AdamW(parallel_model.parameters(), 1e-2),
            0.5,
            data_parallel=DataParallel(parallel_model, 2),
        )
        for seed in range(5):
            inputs, targets, mask = make_batch(6, seed=seed)
            expected = single.train_step(inputs, targets, target_mask=mask)
            got = parallel.train_step(inputs, targets, target_mask=mask)
            self.assertAlmostEqual(got[0], expected[0], places=4)
            self.assertEqual(got[1:], expected[1:])

        replica = parallel.data_parallel.replicas[1]
        self.assertEqual(replica.parameters()[0].data.device.id, 1)
        for got, want in zip(
            compared_parameters(parallel_model), compared_parameters(single_model)
        ):
            np.testing.assert_allclose(got.data.get(), want.data.get(), rtol=1e-3, atol=1e-5)
        for copy_, original in zip(replica.parameters(), parallel_model.parameters()):
            np.testing.assert_array_equal(copy_.data.get(), original.data.get())


if __name__ == "__main__":
    unittest.main()
