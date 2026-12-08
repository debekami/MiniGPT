import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_optim import AdamW, SGD as TensorSGD
from minigpt.autograd.grad_mode import no_grad
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.models.gpt import GPT
from minigpt.optim.sgd import SGD as ArraySGD
from minigpt.serialization.checkpoint import load_training_checkpoint
from minigpt.tokenizer.character import Tokenizer
from minigpt.training.early_stopping import EarlyStopping
from minigpt.training.gpt_trainer import GPTTrainer


class BatchLoader:
    def __init__(self, batches, reported_length=None):
        self.batches = batches
        self.reported_length = reported_length

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        if self.reported_length is not None:
            return self.reported_length
        return len(self.batches)


def tiny_model():
    return GPT(
        vocab_size=3,
        context_length=3,
        embedding_dim=4,
        num_heads=2,
        num_layers=1,
        expansion_factor=2,
        dropout=0.0,
    )


def training_batches():
    return [
        (
            np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64),
            np.array([[1, 2, 0], [1, 0, 2]], dtype=np.int64),
        ),
        (
            np.array([[1, 1, 2]], dtype=np.int64),
            np.array([[1, 2, 0]], dtype=np.int64),
        ),
    ]


@contextmanager
def checkpoint_directory(name):
    path = Path(__file__).parent / f"_checkpoint_{name}"
    path.mkdir()
    try:
        yield str(path)
    finally:
        for child in path.iterdir():
            if child.is_file():
                child.unlink()
        path.rmdir()


class TrainingPipelineTests(unittest.TestCase):
    def test_tensor_sgd_and_adamw_updates_match_expected_values(self):
        parameter = Tensor([2.0, -1.0])
        parameter.grad = np.array([0.5, -0.25], dtype=np.float32)
        TensorSGD([parameter], learning_rate=0.1).step()
        np.testing.assert_allclose(parameter.data, [1.95, -0.975], rtol=1e-6)

        parameter = Tensor([2.0])
        parameter.grad = np.array([0.5], dtype=np.float32)
        optimizer = AdamW(
            [parameter],
            learning_rate=0.1,
            beta1=0.9,
            beta2=0.99,
            eps=1e-8,
            weight_decay=0.1,
        )
        optimizer.step()
        self.assertAlmostEqual(float(parameter.data[0]), 1.88, places=5)
        self.assertAlmostEqual(float(optimizer.m[0][0]), 0.05, places=6)
        self.assertAlmostEqual(float(optimizer.v[0][0]), 0.0025, places=7)
        self.assertEqual(optimizer.t, 1)

    def test_legacy_array_sgd_updates_model_and_skips_missing_gradient(self):
        class FakeModel:
            def __init__(self):
                self.weight = np.array([1.0, -2.0])
                self.gradient = np.array([0.5, 1.0])

            def parameters(self):
                return [(self.weight, self.gradient), (np.array([3.0]), None)]

        model = FakeModel()
        ArraySGD(0.1).step_model(model)
        np.testing.assert_allclose(model.weight, [0.95, -2.1])

    def test_optimizers_skip_none_gradients_and_validate_hyperparameters(self):
        parameter = Tensor([1.0])
        parameter.grad = None
        optimizer = AdamW([parameter])
        optimizer.step()
        self.assertEqual(optimizer.t, 0)
        self.assertEqual(float(parameter.data[0]), 1.0)
        TensorSGD([parameter]).step()
        self.assertEqual(float(parameter.data[0]), 1.0)

        invalid_adamw = (
            {"learning_rate": -0.1},
            {"beta1": 1.0},
            {"beta2": -0.1},
            {"eps": 0.0},
            {"weight_decay": -0.1},
            {"learning_rate": np.inf},
        )
        for kwargs in invalid_adamw:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AdamW([Tensor([1.0])], **kwargs)
        with self.assertRaises(ValueError):
            TensorSGD([Tensor([1.0])], learning_rate=-1.0)
        with self.assertRaises(ValueError):
            ArraySGD(float("nan"))

    def test_adamw_state_roundtrip_and_rejects_malformed_state(self):
        original_parameter = Tensor([1.0, 2.0])
        original_parameter.grad = np.array([0.4, -0.2], dtype=np.float32)
        original_optimizer = AdamW([original_parameter], learning_rate=0.01)
        original_optimizer.step()
        state = original_optimizer.state_dict()

        restored_parameter = Tensor(original_parameter.data.copy())
        restored_optimizer = AdamW([restored_parameter])
        restored_optimizer.load_state_dict(state)
        np.testing.assert_allclose(restored_optimizer.m[0], original_optimizer.m[0])
        np.testing.assert_allclose(restored_optimizer.v[0], original_optimizer.v[0])
        self.assertEqual(restored_optimizer.t, original_optimizer.t)
        self.assertEqual(restored_optimizer.learning_rate, original_optimizer.learning_rate)

        bad_state = dict(state)
        bad_state["m"] = [np.zeros((3,), dtype=np.float32)]
        with self.assertRaises(ValueError):
            restored_optimizer.load_state_dict(bad_state)
        bad_state = dict(state)
        bad_state["v"] = [np.full_like(state["v"][0], -1.0)]
        with self.assertRaises(ValueError):
            restored_optimizer.load_state_dict(bad_state)
        bad_state = dict(state)
        bad_state["m"] = [np.zeros((2,), dtype=np.int64)]
        with self.assertRaises(ValueError):
            restored_optimizer.load_state_dict(bad_state)
        with self.assertRaises(ValueError):
            restored_optimizer.load_state_dict({"t": 1})

    def test_adamw_load_validates_all_state_before_mutating_optimizer(self):
        parameter = Tensor([1.0])
        optimizer = AdamW([parameter], learning_rate=0.02)
        before = optimizer.state_dict()
        bad_state = dict(before)
        bad_state["learning_rate"] = -1.0
        with self.assertRaises(ValueError):
            optimizer.load_state_dict(bad_state)
        self.assertEqual(optimizer.learning_rate, 0.02)
        self.assertEqual(optimizer.t, 0)

    def test_early_stopping_improvement_patience_and_state_roundtrip(self):
        stopping = EarlyStopping(patience=2, min_delta=0.1)
        self.assertTrue(stopping.step(1.0))
        self.assertFalse(stopping.step(0.95))
        self.assertEqual(stopping.counter, 1)
        state = stopping.state_dict()
        restored = EarlyStopping()
        restored.load_state_dict(state)
        self.assertEqual(restored.state_dict(), state)
        self.assertFalse(restored.step(1.05))
        self.assertTrue(restored.should_stop)

    def test_gpt_trains_multiple_batches_and_evaluation_restores_mode(self):
        np.random.seed(2)
        model = tiny_model()
        optimizer = AdamW(model.parameters(), learning_rate=0.01)
        trainer = GPTTrainer(model, optimizer)
        loader = BatchLoader(training_batches())

        history = trainer.fit(
            loader,
            epochs=1,
            verbose=False,
            validation_loader=loader,
        )
        self.assertEqual(len(history["loss"]), 1)
        self.assertEqual(len(history["accuracy"]), 1)
        self.assertTrue(0.0 <= history["accuracy"][0] <= 1.0)
        self.assertTrue(np.isfinite(history["val_loss"][0]))
        self.assertAlmostEqual(
            history["val_perplexity"][0], np.exp(history["val_loss"][0]), places=5
        )
        self.assertTrue(all(block.training for block in model.blocks))

        model.set_training(False)
        metrics = trainer.evaluate(loader)
        self.assertTrue(all(not block.training for block in model.blocks))
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertAlmostEqual(metrics["perplexity"], np.exp(metrics["loss"]), places=5)
        model.set_training(True)

    def test_evaluate_aggregates_loss_and_accuracy_by_active_token_weight(self):
        np.random.seed(23)
        model = tiny_model()
        model.set_training(False)
        trainer = GPTTrainer(model, AdamW(model.parameters()))
        batches = [
            (
                np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64),
                np.array([[1, 2, 0], [1, 0, 2]], dtype=np.int64),
                np.array([[1.0, 0.0, 1.0], [0.5, 0.0, 0.0]], dtype=np.float32),
            ),
            (
                np.array([[1, 1, 2]], dtype=np.int64),
                np.array([[1, 2, 0]], dtype=np.int64),
                np.array([[0.25, 1.0, 1.0]], dtype=np.float32),
            ),
        ]
        expected_loss_sum = 0.0
        expected_correct_sum = 0.0
        total_weight = 0.0
        with no_grad():
            for inputs, targets, mask in batches:
                logits = model(inputs)
                loss = sparse_cross_entropy(logits, targets, mask=mask)
                predictions = logits.data.argmax(axis=-1)
                weight = float(mask.sum())
                expected_loss_sum += float(loss.data) * weight
                expected_correct_sum += float(
                    ((predictions == targets) * mask).sum()
                )
                total_weight += weight

        metrics = trainer.evaluate(BatchLoader(batches))
        expected_loss = expected_loss_sum / total_weight
        expected_accuracy = expected_correct_sum / total_weight
        self.assertAlmostEqual(metrics["loss"], expected_loss, places=6)
        self.assertAlmostEqual(metrics["accuracy"], expected_accuracy, places=6)
        self.assertAlmostEqual(metrics["perplexity"], np.exp(expected_loss), places=5)
        self.assertTrue(all(not block.training for block in model.blocks))

    def test_empty_loader_and_zero_active_tokens_are_rejected(self):
        model = tiny_model()
        optimizer = AdamW(model.parameters())
        trainer = GPTTrainer(model, optimizer)
        with self.assertRaises(ValueError):
            trainer.fit(BatchLoader([]), epochs=1, verbose=False)
        with self.assertRaises(ValueError):
            trainer.fit(
                BatchLoader([], reported_length=1),
                epochs=1,
                verbose=False,
            )

        inputs, targets = training_batches()[0]
        step_count = optimizer.t
        with self.assertRaises(ValueError):
            trainer.train_step(
                inputs,
                targets,
                target_mask=np.zeros_like(targets, dtype=np.float32),
            )
        self.assertEqual(optimizer.t, step_count)

    def test_early_stopping_state_is_not_reset_during_resume_fit(self):
        np.random.seed(4)
        model = tiny_model()
        optimizer = AdamW(model.parameters(), learning_rate=0.001)
        trainer = GPTTrainer(model, optimizer)
        stopping = EarlyStopping(patience=5)
        saved_state = {
            "patience": 5,
            "min_delta": 0.0,
            "best_loss": -100.0,
            "counter": 2,
            "should_stop": False,
        }
        with checkpoint_directory("early_stopping") as directory:
            trainer.fit(
                BatchLoader(training_batches()),
                epochs=1,
                verbose=False,
                validation_loader=BatchLoader(training_batches()),
                tokenizer=Tokenizer(),
                resume_checkpoint_path=directory,
                early_stopping=stopping,
                start_epoch=3,
                best_val_loss=-100.0,
                early_stopping_state=saved_state,
            )
            self.assertEqual(stopping.counter, 3)
            _, _, _, epoch, metadata = load_training_checkpoint(
                directory,
                return_metadata=True,
            )
            self.assertEqual(epoch, 4)
            self.assertEqual(metadata["early_stopping"]["counter"], 3)

    def test_checkpoint_resume_matches_uninterrupted_training(self):
        batches = training_batches()
        validation = BatchLoader(batches)

        np.random.seed(17)
        continuous_model = tiny_model()
        continuous_optimizer = AdamW(continuous_model.parameters(), learning_rate=0.003)
        GPTTrainer(continuous_model, continuous_optimizer).fit(
            BatchLoader(batches),
            epochs=2,
            verbose=False,
            validation_loader=validation,
        )

        with checkpoint_directory("resume") as directory:
            np.random.seed(17)
            first_model = tiny_model()
            first_optimizer = AdamW(first_model.parameters(), learning_rate=0.003)
            GPTTrainer(first_model, first_optimizer).fit(
                BatchLoader(batches),
                epochs=1,
                verbose=False,
                validation_loader=validation,
                tokenizer=Tokenizer(),
                resume_checkpoint_path=directory,
            )

            resumed_model, tokenizer, resumed_optimizer, epoch, metadata = (
                load_training_checkpoint(directory, return_metadata=True)
            )
            GPTTrainer(resumed_model, resumed_optimizer).fit(
                BatchLoader(batches),
                epochs=1,
                verbose=False,
                validation_loader=validation,
                tokenizer=tokenizer,
                resume_checkpoint_path=directory,
                start_epoch=epoch,
                best_val_loss=metadata["best_val_loss"],
            )

            for expected, actual in zip(
                continuous_model.parameters(), resumed_model.parameters()
            ):
                np.testing.assert_allclose(actual.data, expected.data, rtol=1e-6, atol=1e-7)
            self.assertEqual(resumed_optimizer.t, continuous_optimizer.t)
            for expected, actual in zip(continuous_optimizer.m, resumed_optimizer.m):
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
            for expected, actual in zip(continuous_optimizer.v, resumed_optimizer.v):
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

    def test_incomplete_optimizer_checkpoint_is_rejected(self):
        np.random.seed(5)
        model = tiny_model()
        with checkpoint_directory("incomplete") as directory:
            # Create a valid model checkpoint and only one optimizer-state file.
            from minigpt.serialization.checkpoint import save_checkpoint

            save_checkpoint(model, Tokenizer(), directory)
            Path(directory, "optimizer.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_training_checkpoint(directory)

        with checkpoint_directory("missing_optimizer") as directory:
            np.random.seed(6)
            model = tiny_model()
            from minigpt.serialization.checkpoint import save_checkpoint

            save_checkpoint(model, Tokenizer(), directory)
            Path(directory, "training.json").write_text(
                '{"epoch": 1}', encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_training_checkpoint(directory)


if __name__ == "__main__":
    unittest.main()
