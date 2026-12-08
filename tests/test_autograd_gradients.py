import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd.grad_mode import is_grad_enabled, no_grad
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import sparse_cross_entropy


class AutogradGradientTests(unittest.TestCase):
    epsilon = 1e-3

    def finite_difference(self, objective, inputs):
        gradients = [np.zeros_like(value, dtype=np.float64) for value in inputs]
        for input_index, value in enumerate(inputs):
            for index in np.ndindex(value.shape):
                plus = [item.copy() for item in inputs]
                minus = [item.copy() for item in inputs]
                plus[input_index][index] += self.epsilon
                minus[input_index][index] -= self.epsilon
                gradients[input_index][index] = (
                    objective(plus) - objective(minus)
                ) / (2 * self.epsilon)
        return gradients

    def check_gradients(self, inputs, build, objective):
        tensors = [Tensor(value) for value in inputs]
        output = build(tensors)
        output.backward()
        analytical = [tensor.grad.copy() for tensor in tensors]
        numerical = self.finite_difference(objective, inputs)
        for actual, expected in zip(analytical, numerical):
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=5e-3,
                atol=5e-3,
            )

    def test_mean_gradients_for_none_single_and_multiple_axes(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 10 + 0.2
        for axis in (None, 1, (0, 2)):
            with self.subTest(axis=axis):
                output_shape = np.mean(values, axis=axis).shape
                weights = np.arange(
                    max(1, int(np.prod(output_shape))), dtype=np.float32
                ).reshape(output_shape) / 7 + 0.3

                def build(tensors):
                    return (tensors[0].mean(axis=axis) * weights).sum()

                def objective(arrays):
                    return float(np.sum(np.mean(arrays[0], axis=axis) * weights))

                self.check_gradients([values], build, objective)

    def test_matmul_gradients(self):
        left = np.array(
            [[[0.2, -0.3, 0.7], [0.4, 0.6, -0.2]],
             [[-0.1, 0.8, 0.3], [0.9, -0.4, 0.5]]],
            dtype=np.float32,
        )
        right = np.array(
            [[[0.3, 0.1], [-0.5, 0.8], [0.2, -0.4]]], dtype=np.float32
        )
        weights = np.array(
            [[[0.7, -0.2], [0.5, 0.9]], [[-0.3, 0.4], [0.6, -0.1]]],
            dtype=np.float32,
        )

        self.check_gradients(
            [left, right],
            lambda t: ((t[0] @ t[1]) * weights).sum(),
            lambda a: float(np.sum((a[0] @ a[1]) * weights)),
        )

    def test_linear_gradients_with_broadcast_bias(self):
        inputs = np.arange(12, dtype=np.float32).reshape(2, 2, 3) / 10 - 0.4
        weights = np.arange(6, dtype=np.float32).reshape(3, 2) / 8 - 0.2
        bias = np.array([0.1, -0.3], dtype=np.float32)
        upstream = np.arange(8, dtype=np.float32).reshape(2, 2, 2) / 9 + 0.2

        self.check_gradients(
            [inputs, weights, bias],
            lambda t: (t[0].linear(t[1], t[2]) * upstream).sum(),
            lambda a: float(np.sum((a[0] @ a[1] + a[2]) * upstream)),
        )

    def test_layer_norm_gradients_for_input_scale_and_offset(self):
        inputs = np.array([[0.2, -0.5, 0.8], [1.1, 0.3, -0.7]], dtype=np.float32)
        gamma = np.array([0.8, 1.2, -0.4], dtype=np.float32)
        beta = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        upstream = np.array([[0.3, -0.7, 0.5], [-0.2, 0.9, 0.4]], dtype=np.float32)
        eps = 1e-5

        def objective(arrays):
            mean = arrays[0].mean(axis=-1, keepdims=True)
            centered = arrays[0] - mean
            variance = np.mean(centered**2, axis=-1, keepdims=True)
            normalized = centered / np.sqrt(variance + eps)
            return float(np.sum((normalized * arrays[1] + arrays[2]) * upstream))

        self.check_gradients(
            [inputs, gamma, beta],
            lambda t: (t[0].layer_norm(t[1], t[2], eps) * upstream).sum(),
            objective,
        )

    def test_gelu_gradients(self):
        inputs = np.array([-1.1, -0.4, 0.3, 0.9], dtype=np.float32)
        upstream = np.array([0.2, -0.8, 0.4, 0.7], dtype=np.float32)
        self.check_gradients(
            [inputs],
            lambda t: (t[0].gelu() * upstream).sum(),
            lambda a: float(np.sum(0.5 * a[0] * (1 + np.tanh(
                0.7978845608028654 * (a[0] + 0.044715 * a[0] ** 3)
            )) * upstream)),
        )

    def test_softmax_and_log_softmax_gradients(self):
        values = np.array([[0.3, -0.8, 1.1], [-0.2, 0.7, 0.4]], dtype=np.float32)
        upstream = np.array([[0.4, -0.3, 0.9], [0.2, 0.8, -0.5]], dtype=np.float32)
        for operation in ("softmax", "log_softmax"):
            with self.subTest(operation=operation):
                def objective(arrays):
                    shifted = arrays[0] - np.max(arrays[0], axis=-1, keepdims=True)
                    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
                    output = np.exp(log_probs) if operation == "softmax" else log_probs
                    return float(np.sum(output * upstream))

                def build(tensors):
                    output = getattr(tensors[0], operation)()
                    return (output * upstream).sum()

                self.check_gradients([values], build, objective)

    def test_sparse_cross_entropy_gradient_with_mask(self):
        logits = np.array([[1.2, -0.4, 0.7], [-0.3, 0.9, 0.1]], dtype=np.float32)
        targets = np.array([2, 0], dtype=np.int64)
        mask = np.array([1.0, 0.25], dtype=np.float32)

        def objective(arrays):
            shifted = arrays[0] - np.max(arrays[0], axis=-1, keepdims=True)
            log_normalizer = np.log(np.exp(shifted).sum(axis=-1)) + np.max(
                arrays[0], axis=-1
            )
            losses = log_normalizer - arrays[0][np.arange(2), targets]
            return float(np.sum(losses * mask) / mask.sum())

        self.check_gradients(
            [logits],
            lambda t: sparse_cross_entropy(t[0], targets, mask=mask),
            objective,
        )

    def test_sparse_cross_entropy_is_stable_and_rejects_bad_targets_or_masks(self):
        logits = Tensor([[10000.0, 9999.0, -10000.0]])
        loss = sparse_cross_entropy(logits, np.array([1]))
        self.assertTrue(np.isfinite(float(loss.data)))
        for target in (-1, 3):
            with self.subTest(target=target), self.assertRaises(ValueError):
                sparse_cross_entropy(Tensor([[0.0, 1.0, 2.0]]), np.array([target]))
        with self.assertRaises(ValueError):
            sparse_cross_entropy(
                Tensor([[0.0, 1.0, 2.0]]),
                np.array([1]),
                mask=np.array([0.0]),
            )

    def test_transpose_and_T_gradients_for_matrix_and_higher_rank(self):
        for shape in ((2, 3), (2, 3, 4)):
            with self.subTest(shape=shape):
                values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 10
                upstream = np.arange(values.T.size, dtype=np.float32).reshape(values.T.shape) / 5
                tensor = Tensor(values)
                transposed = tensor.T
                self.assertEqual(transposed.data.shape, values.T.shape)
                (transposed * upstream).sum().backward()
                np.testing.assert_allclose(tensor.grad, upstream.T)

    def test_broadcast_arithmetic_gradients(self):
        left = np.array([[0.7], [1.2]], dtype=np.float32)
        right = np.array([[1.3, 0.9, 1.8]], dtype=np.float32)
        for operation in ("add", "sub", "mul", "div", "pow"):
            with self.subTest(operation=operation):
                def build(tensors):
                    a, b = tensors
                    if operation == "add":
                        output = a + b
                    elif operation == "sub":
                        output = a - b
                    elif operation == "mul":
                        output = a * b
                    elif operation == "div":
                        output = a / b
                    else:
                        output = (a / b) ** 2.3
                    return output.sum()

                def objective(arrays):
                    a, b = arrays
                    if operation == "add":
                        output = a + b
                    elif operation == "sub":
                        output = a - b
                    elif operation == "mul":
                        output = a * b
                    elif operation == "div":
                        output = a / b
                    else:
                        output = (a / b) ** 2.3
                    return float(np.sum(output))

                self.check_gradients([left, right], build, objective)

    def test_relu_gradient_away_from_kink(self):
        values = np.array([-1.2, -0.3, 0.4, 1.1], dtype=np.float32)
        tensor = Tensor(values)
        tensor.relu().sum().backward()
        np.testing.assert_array_equal(tensor.grad, [0.0, 0.0, 1.0, 1.0])

    def test_repeated_gather_indices_accumulate_gradients(self):
        values = np.arange(12, dtype=np.float32).reshape(4, 3) / 4
        indices = np.array([1, 1, 3], dtype=np.int64)
        tensor = Tensor(values)
        tensor.gather(indices).sum().backward()
        expected = np.zeros_like(values)
        expected[1] = 2
        expected[3] = 1
        np.testing.assert_array_equal(tensor.grad, expected)

        last_values = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 5
        last_indices = np.array([[1, 1, 3], [2, 2, 0]], dtype=np.int64)
        tensor = Tensor(last_values)
        tensor.gather_last(last_indices).sum().backward()
        expected_last = np.zeros_like(last_values)
        np.put_along_axis(expected_last, last_indices[..., None], 1, axis=-1)
        np.testing.assert_array_equal(tensor.grad, expected_last)

    def test_swapaxes_matmul_and_repeated_backward_accumulation(self):
        values = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 10
        tensor = Tensor(values)
        loss = (tensor.swapaxes(1, 2) * 2).sum()
        loss.backward()
        np.testing.assert_allclose(tensor.grad, 2.0)
        loss.backward()
        np.testing.assert_allclose(tensor.grad, 4.0)

    def test_transpose_method_and_vector_gradient(self):
        values = np.array([0.3, -0.5, 1.2], dtype=np.float32)
        tensor = Tensor(values)
        transposed = tensor.transpose()
        self.assertEqual(transposed.data.shape, values.shape)
        transposed.sum().backward()
        np.testing.assert_allclose(tensor.grad, np.ones_like(values))

    def test_no_grad_disables_graph_and_restores_state_after_exception(self):
        source = Tensor([1.0, 2.0])
        with no_grad():
            output = source * 2
            self.assertFalse(is_grad_enabled())
            self.assertEqual(output.parents, ())
            self.assertEqual(output.op, "")
            self.assertIsNone(output.grad)
        self.assertTrue(is_grad_enabled())

        with self.assertRaises(RuntimeError):
            with no_grad():
                raise RuntimeError("test")
        self.assertTrue(is_grad_enabled())


if __name__ == "__main__":
    unittest.main()
