import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd.losses import mse as value_mse
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import cross_entropy, sparse_cross_entropy
from minigpt.autograd.value import Value
from minigpt.nn.losses import mse, mse_derivative


class LossTests(unittest.TestCase):
    def finite_difference(self, objective, values, epsilon=1e-3):
        gradients = np.zeros_like(values, dtype=np.float64)
        for index in np.ndindex(values.shape):
            plus = values.copy()
            minus = values.copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            gradients[index] = (objective(plus) - objective(minus)) / (2 * epsilon)
        return gradients

    def test_dense_cross_entropy_gradient_finite_differences(self):
        logits_data = np.array(
            [[0.4, -0.7, 1.2], [-0.3, 0.8, 0.1]], dtype=np.float32
        )
        targets_data = np.array(
            [[0.0, 0.0, 1.0], [0.25, 0.75, 0.0]], dtype=np.float32
        )
        logits = Tensor(logits_data)
        loss = cross_entropy(logits, Tensor(targets_data))
        loss.backward()

        def objective(values):
            shifted = values - values.max(axis=-1, keepdims=True)
            log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
            return float(-np.sum(log_probs * targets_data) / len(values))

        np.testing.assert_allclose(
            logits.grad,
            self.finite_difference(objective, logits_data),
            rtol=5e-3,
            atol=5e-3,
        )

    def test_dense_cross_entropy_is_stable_for_large_positive_and_negative_logits(self):
        logits = Tensor([[10000.0, 9999.0, -10000.0], [-10000.0, -10001.0, -9999.0]])
        targets = Tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        loss = cross_entropy(logits, targets)
        self.assertTrue(np.isfinite(float(loss.data)))
        self.assertGreater(float(loss.data), 0.0)

    def test_dense_cross_entropy_supports_negative_infinity_class_mask(self):
        logits = Tensor([[0.2, -np.inf, 0.9]])
        targets = Tensor([[0.25, 0.0, 0.75]])
        loss = cross_entropy(logits, targets)
        loss.backward()

        self.assertTrue(np.isfinite(float(loss.data)))
        self.assertTrue(np.isfinite(logits.grad).all())
        self.assertAlmostEqual(float(logits.grad[0, 1]), 0.0, places=7)
        with self.assertRaises(ValueError):
            cross_entropy(logits, Tensor([[0.0, 1.0, 0.0]]))

    def test_dense_cross_entropy_rejects_nan_positive_infinity_and_all_masked_rows(self):
        targets = Tensor([[0.0, 1.0]])
        invalid_logits = (
            [[np.nan, 0.0]],
            [[np.inf, 0.0]],
            [[-np.inf, -np.inf]],
        )
        for values in invalid_logits:
            with self.subTest(values=values), self.assertRaises(ValueError):
                cross_entropy(Tensor(values), targets)

    def test_dense_cross_entropy_rejects_mismatched_and_empty_shapes(self):
        with self.assertRaises(ValueError):
            cross_entropy(Tensor([[1.0, 2.0]]), Tensor([[1.0, 0.0, 0.0]]))
        with self.assertRaises(ValueError):
            cross_entropy(Tensor(np.empty((0, 3))), Tensor(np.empty((0, 3))))

    def test_sparse_cross_entropy_gradient_without_mask_finite_differences(self):
        logits_data = np.array([[0.2, -0.4, 0.9], [1.1, 0.1, -0.6]], dtype=np.float32)
        targets = np.array([2, 0], dtype=np.int64)
        logits = Tensor(logits_data)
        sparse_cross_entropy(logits, targets).backward()

        def objective(values):
            shifted = values - values.max(axis=-1, keepdims=True)
            log_normalizer = np.log(np.exp(shifted).sum(axis=-1)) + values.max(axis=-1)
            return float(np.mean(log_normalizer - values[np.arange(len(targets)), targets]))

        np.testing.assert_allclose(
            logits.grad,
            self.finite_difference(objective, logits_data),
            rtol=5e-3,
            atol=5e-3,
        )

    def test_sparse_cross_entropy_zero_masked_token_has_zero_gradient(self):
        logits = Tensor([[0.2, -np.inf, 0.9], [1.1, 0.1, -0.6]])
        sparse_cross_entropy(
            logits,
            np.array([1, 0]),
            mask=np.array([0.0, 1.0]),
        ).backward()
        np.testing.assert_allclose(logits.grad[0], np.zeros(3), atol=1e-7)
        with self.assertRaises(ValueError):
            sparse_cross_entropy(
                Tensor([[0.2, -np.inf, 0.9]]),
                np.array([1]),
                mask=np.array([1.0]),
            )

    def test_sparse_cross_entropy_stability_empty_logits_and_targets(self):
        logits = Tensor([[10000.0, 9999.0, -10000.0]])
        loss = sparse_cross_entropy(logits, np.array([1]))
        self.assertTrue(np.isfinite(float(loss.data)))

        with self.assertRaises(ValueError):
            sparse_cross_entropy(Tensor(np.empty((2, 3))), np.array([], dtype=np.int64))
        with self.assertRaises(ValueError):
            sparse_cross_entropy(Tensor(np.empty((2, 0))), np.array([0, 0]))

    def test_sparse_cross_entropy_supports_negative_infinity_class_mask(self):
        logits = Tensor([[0.2, -np.inf, 0.9]])
        loss = sparse_cross_entropy(logits, np.array([2]))
        loss.backward()

        self.assertTrue(np.isfinite(float(loss.data)))
        self.assertTrue(np.isfinite(logits.grad).all())
        self.assertAlmostEqual(float(logits.grad[0, 1]), 0.0, places=7)
        with self.assertRaises(ValueError):
            sparse_cross_entropy(Tensor([[0.2, -np.inf, 0.9]]), np.array([1]))

    def test_sparse_cross_entropy_rejects_nan_positive_infinity_and_all_masked_rows(self):
        invalid_logits = (
            [[np.nan, 0.0]],
            [[np.inf, 0.0]],
            [[-np.inf, -np.inf]],
        )
        for values in invalid_logits:
            with self.subTest(values=values), self.assertRaises(ValueError):
                sparse_cross_entropy(Tensor(values), np.array([1]))

    def test_sparse_cross_entropy_rejects_invalid_indices_and_mask_shapes(self):
        logits = Tensor([[0.0, 1.0, 2.0]])
        for targets in (
            np.array([-1]),
            np.array([3]),
            np.array([1.5]),
            np.array([np.nan]),
        ):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                sparse_cross_entropy(logits, targets)
        with self.assertRaises(ValueError):
            sparse_cross_entropy(logits, np.array([1]), mask=np.ones((1, 1)))

    def test_sparse_cross_entropy_rejects_invalid_masks(self):
        logits = Tensor([[0.0, 1.0, 2.0]])
        targets = np.array([1])
        invalid_masks = (
            np.array([0.0]),
            np.array([-1.0]),
            np.array([np.nan]),
            np.array([np.inf]),
            np.array([-np.inf]),
        )
        for mask in invalid_masks:
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                sparse_cross_entropy(logits, targets, mask=mask)

    def test_nn_mse_gradient_finite_differences(self):
        predictions = np.array([[0.2, -0.7], [1.1, 0.4]], dtype=np.float64)
        targets = np.array([[0.1, 0.3], [-0.2, 0.8]], dtype=np.float64)
        analytic = mse_derivative(predictions, targets)
        numeric = self.finite_difference(
            lambda values: float(np.mean((values - targets) ** 2)),
            predictions,
        )
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(mse(predictions, targets), float(np.mean((predictions - targets) ** 2)))

    def test_nn_mse_rejects_empty_or_mismatched_data(self):
        for function in (mse, mse_derivative):
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(np.array([]), np.array([]))
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(np.array([1.0, 2.0]), np.array([1.0]))

    def test_value_mse_gradient_finite_differences_and_validation(self):
        predictions_data = np.array([0.2, -0.7, 1.1], dtype=np.float64)
        targets = np.array([0.1, 0.3, -0.2], dtype=np.float64)
        predictions = [Value(value) for value in predictions_data]
        loss = value_mse(predictions, targets)
        loss.backward()
        numeric = self.finite_difference(
            lambda values: float(np.mean((values - targets) ** 2)),
            predictions_data,
        )
        np.testing.assert_allclose(
            [prediction.grad for prediction in predictions],
            numeric,
            rtol=1e-6,
            atol=1e-6,
        )
        with self.assertRaises(ValueError):
            value_mse([], [])
        with self.assertRaises(ValueError):
            value_mse([Value(1.0)], [0.0, 2.0])


if __name__ == "__main__":
    unittest.main()
