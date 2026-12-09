"""Fused operations must give the gradients of the plain ones. No training."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd import xp as backend
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.models.gpt import GPT
from minigpt.transformer.attention import (
    MultiHeadAttention,
    causal_mask,
    scaled_dot_product_attention,
)

HEADS = 2


def plain_attention(query, key, value):
    def split(x):
        batch, length, width = x.data.shape
        return x.reshape(batch, length, HEADS, width // HEADS).swapaxes(1, 2)

    output, _ = scaled_dot_product_attention(split(query), split(key), split(value))
    return output.swapaxes(1, 2).reshape(*query.data.shape)


class FusedOperationTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)
        self.rng = np.random.default_rng(0)

    def array(self, *shape):
        return self.rng.normal(size=shape).astype(np.float32)

    def test_attention_matches_the_plain_operations(self):
        arrays = [self.array(3, 5, 8) for _ in range(3)]
        upstream = self.array(3, 5, 8)
        results = []
        for build in (
            lambda q, k, v: q.attention(k, v, HEADS, causal_mask(5)),
            plain_attention,
        ):
            tensors = [Tensor(x.copy()) for x in arrays]
            output = build(*tensors)
            (output * upstream).sum().backward()
            results.append([output.data] + [t.grad for t in tensors])
        for fused, plain in zip(*results):
            np.testing.assert_allclose(fused, plain, rtol=1e-4, atol=1e-6)

    def test_attention_gradient_matches_finite_differences(self):
        arrays = [self.array(1, 3, 4).astype(np.float64) for _ in range(3)]
        upstream = self.array(1, 3, 4)

        def run(values):
            tensors = [Tensor(x) for x in values]
            q, k, v = tensors
            return tensors, q.attention(k, v, HEADS, causal_mask(3))

        tensors, output = run(arrays)
        (output * upstream).sum().backward()
        for which, tensor in enumerate(tensors):
            for index in np.ndindex(arrays[which].shape):
                sides = []
                for step in (1e-5, -1e-5):
                    moved = [x.copy() for x in arrays]
                    moved[which][index] += step
                    sides.append(float(np.sum(run(moved)[1].data * upstream)))
                numeric = (sides[0] - sides[1]) / 2e-5
                self.assertAlmostEqual(float(tensor.grad[index]), numeric, places=4)

    def test_attention_cannot_see_the_future(self):
        layer = MultiHeadAttention(8, HEADS)
        first = self.array(1, 6, 8)
        second = first.copy()
        second[:, 4:] += 1
        a, b = layer(Tensor(first)).data, layer(Tensor(second)).data
        np.testing.assert_allclose(a[:, :4], b[:, :4], atol=1e-6)
        self.assertGreater(abs(a[:, 4:] - b[:, 4:]).max(), 1e-3)

    def test_linear_matches_for_every_rank(self):
        weights, bias = self.array(4, 3), self.array(3)
        for shape in ((5, 4), (2, 5, 4), (2, 2, 5, 4)):
            x, upstream = self.array(*shape), self.array(*shape[:-1], 3)
            fused = [Tensor(v.copy()) for v in (x, weights, bias)]
            output = fused[0].linear(fused[1], fused[2])
            (output * upstream).sum().backward()
            np.testing.assert_allclose(output.data, x @ weights + bias, atol=1e-5)
            rows, grads = x.reshape(-1, 4), upstream.reshape(-1, 3)
            for tensor, expected in zip(fused, (
                upstream @ weights.T, rows.T @ grads, grads.sum(axis=0)
            )):
                np.testing.assert_allclose(tensor.grad, expected, rtol=1e-4, atol=1e-5)

    def test_dropout_scales_and_masks_both_directions(self):
        np.random.seed(0)
        tensor = Tensor(np.ones((50, 40), dtype=np.float32))
        output = tensor.dropout(0.25)
        output.sum().backward()
        np.testing.assert_array_equal(tensor.grad, output.data)
        self.assertEqual(
            set(np.unique(output.data)), {np.float32(0), np.float32(1 / 0.75)}
        )

    def test_shared_tensor_gradients_do_not_alias(self):
        x = Tensor(np.array([1.0, 2.0], dtype=np.float32))
        y = x * 3
        # y feeds both sides of two additions, so its gradient is reused a lot.
        (((y + y) + y) * y).sum().backward()
        np.testing.assert_allclose(x.grad, 6 * 9 * x.data)

    def test_second_backward_accumulates_the_same_gradient(self):
        np.random.seed(1)
        model = GPT(vocab_size=16, context_length=8, embedding_dim=8, num_heads=2,
                    num_layers=2, dropout=0.1)
        tokens = np.arange(16).reshape(2, 8)
        loss = sparse_cross_entropy(model(tokens), tokens, mask=np.eye(2, 8) + 1)
        loss.backward()
        first = [p.grad.copy() for p in model.parameters()]
        loss.backward()
        for parameter, gradient in zip(model.parameters(), first):
            np.testing.assert_allclose(parameter.grad, 2 * gradient, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
