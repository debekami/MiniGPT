import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from minigpt.autograd import xp as backend_state
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_optim import AdamW
from minigpt.transformer import attention as attention_module
from minigpt.transformer import embedding as embedding_module
from minigpt.transformer.attention import scaled_dot_product_attention
from minigpt.transformer.embedding import GPTEmbedding


def to_numpy(array):
    get = getattr(array, "get", None)
    return get() if callable(get) else np.asarray(array)


class BackendTests(unittest.TestCase):
    def setUp(self):
        backend_state.set_gpu(False)

    def tearDown(self):
        backend_state.set_gpu(False)

    def test_tensor_cpu_creation_and_operations(self):
        tensor = Tensor([[1.0, 2.0], [3.0, 4.0]])
        result = (tensor * 2.0 + 1.0).sum()
        result.backward()

        self.assertIsInstance(tensor.data, np.ndarray)
        np.testing.assert_allclose(to_numpy(result.data), 24.0)
        np.testing.assert_allclose(to_numpy(tensor.grad), 2.0)

    def test_gelu_forward_and_backward(self):
        values = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        tensor = Tensor(values)
        result = tensor.gelu()
        result.sum().backward()

        coef = 0.7978845608028654
        cubic = 0.044715
        inner = coef * (values + cubic * values**3)
        expected = 0.5 * values * (1.0 + np.tanh(inner))
        tanh_inner = np.tanh(inner)
        expected_grad = (
            0.5 * (1.0 + tanh_inner)
            + 0.5 * values * (1.0 - tanh_inner**2)
            * coef * (1.0 + 3.0 * cubic * values**2)
        )

        np.testing.assert_allclose(to_numpy(result.data), expected, rtol=1e-6)
        np.testing.assert_allclose(to_numpy(tensor.grad), expected_grad, rtol=1e-6)

    def test_causal_attention_masks_future_positions(self):
        query = Tensor(np.ones((1, 3, 2), dtype=np.float32))
        key = Tensor(np.ones((1, 3, 2), dtype=np.float32))
        value = Tensor(np.array([[[1, 0], [0, 1], [4, 4]]], dtype=np.float32))

        _, weights = scaled_dot_product_attention(query, key, value)

        weights_np = to_numpy(weights.data)
        np.testing.assert_allclose(weights_np[0, 0], [1.0, 0.0, 0.0])
        # The key holds the device too (None on the CPU): every GPU needs
        # its own copy when training on several cards.
        self.assertIn((np, None, 3), attention_module._CAUSAL_MASKS)
        self.assertIsInstance(attention_module._CAUSAL_MASKS[(np, None, 3)], np.ndarray)

    def test_position_embedding_cache_uses_current_backend(self):
        embedding = GPTEmbedding(vocab_size=8, context_length=4, embedding_dim=3)
        result = embedding(np.array([[1, 2, 3]], dtype=np.int64))

        self.assertEqual(result.data.shape, (1, 3, 3))
        self.assertIn((np, None, 3), embedding._position_indices)
        self.assertIsInstance(embedding._position_indices[(np, None, 3)], np.ndarray)

    def test_adamw_step_updates_parameter(self):
        parameter = Tensor([2.0])
        (parameter * parameter).sum().backward()
        optimizer = AdamW([parameter], learning_rate=0.1, weight_decay=0.0)
        optimizer.step()

        self.assertLess(float(parameter.data[0]), 2.0)
        self.assertEqual(optimizer.t, 1)
        self.assertIsInstance(optimizer.m[0], np.ndarray)

    def test_backend_is_read_after_modules_were_imported(self):
        # All backend-dependent modules are imported above, before this call.
        backend_state.set_gpu(False)
        tensor = Tensor([1.0, 2.0])
        output = tensor.gelu()
        self.assertIs(backend_state.get_xp(), np)
        self.assertIsInstance(output.data, np.ndarray)

    def test_cli_defaults_to_cpu_and_passes_device_to_runtime(self):
        import minigpt.cli as cli

        parser = cli.build_parser()
        self.assertEqual(parser.parse_args([]).device, "cpu")
        self.assertEqual(parser.parse_args(["--device", "cpu"]).device, "cpu")
        self.assertEqual(parser.parse_args(["--device", "gpu"]).device, "gpu")

        source = Path(cli.__file__).read_text(encoding="utf-8")
        runtime_import = source.index("from minigpt.runtime import GenerationConfig, InferenceRuntime")
        runtime_load = source.index("InferenceRuntime.from_checkpoint(")
        self.assertLess(runtime_import, runtime_load)
        self.assertIn("device=args.device", source)
        self.assertNotIn("from minigpt.generation.generator import generate", source)
        self.assertNotIn("from minigpt.serialization.checkpoint import load_checkpoint", source)

    @unittest.skipUnless(backend_state.gpu_available(), "CuPy/CUDA unavailable")
    def test_gpu_operations_and_cpu_gpu_parity_and_cache_isolation(self):
        # Exercise CPU first, then switch after the modules and CPU caches exist.
        query_cpu = Tensor(np.ones((1, 3, 2), dtype=np.float32))
        key_cpu = Tensor(np.ones((1, 3, 2), dtype=np.float32))
        value_data = np.array([[[1, 0], [0, 1], [4, 4]]], dtype=np.float32)
        value_cpu = Tensor(value_data)
        _, weights_cpu = scaled_dot_product_attention(query_cpu, key_cpu, value_cpu)
        embedding_cpu = GPTEmbedding(8, 4, 3)
        output_cpu = embedding_cpu(np.array([[1, 2, 3]], dtype=np.int64))

        backend_state.set_gpu(True)
        xp = backend_state.get_xp()
        query_gpu = Tensor(np.ones((1, 3, 2), dtype=np.float32))
        key_gpu = Tensor(np.ones((1, 3, 2), dtype=np.float32))
        value_gpu = Tensor(value_data)
        _, weights_gpu = scaled_dot_product_attention(query_gpu, key_gpu, value_gpu)
        embedding_gpu = GPTEmbedding(8, 4, 3)

        self.assertIsInstance(query_gpu.data, xp.ndarray)
        self.assertIsInstance(attention_module._CAUSAL_MASKS[(xp, 3)], xp.ndarray)
        self.assertIsInstance(embedding_gpu._position_indices[(xp, 3)], xp.ndarray)
        for gpu_parameter, cpu_parameter in zip(
            embedding_gpu.parameters(), embedding_cpu.parameters()
        ):
            gpu_parameter.data[...] = xp.asarray(to_numpy(cpu_parameter.data))
        output_gpu = embedding_gpu(np.array([[1, 2, 3]], dtype=np.int64))
        np.testing.assert_allclose(to_numpy(weights_gpu.data), to_numpy(weights_cpu.data))
        np.testing.assert_allclose(to_numpy(output_gpu.data), to_numpy(output_cpu.data))

        parameter = Tensor([2.0])
        (parameter * parameter).sum().backward()
        optimizer = AdamW([parameter], learning_rate=0.1, weight_decay=0.0)
        optimizer.step()
        self.assertIsInstance(optimizer.m[0], xp.ndarray)


if __name__ == "__main__":
    unittest.main()
