import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.autograd import xp as backend
from minigpt.autograd.grad_mode import no_grad
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.tensor_optim import AdamW
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint, save_checkpoint
from minigpt.tokenizer.character import Tokenizer
from minigpt.training.data_parallel import DataParallel
from minigpt.training.gpt_trainer import GPTTrainer


def make_model(tied=True, seed=0):
    np.random.seed(seed)
    return GPT(11, 6, embedding_dim=8, num_heads=2, num_layers=1, tie_embeddings=tied)


def batch(seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 11, size=(3, 6)), rng.integers(0, 11, size=(3, 6))


class TiedEmbeddingTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)

    def test_output_layer_reuses_the_embedding_matrix(self):
        tied, untied = make_model(True), make_model(False)
        saved = sum(p.data.size for p in untied.parameters()) - sum(
            p.data.size for p in tied.parameters()
        )
        self.assertEqual(saved, 11 * 8)
        inputs, _ = batch()
        with no_grad():
            logits = tied(inputs).data
        self.assertEqual(logits.shape, (3, 6, 11))
        # Embeddings are never decayed, the tied matrix included.
        decayed = {id(p) for p, d in zip(tied.parameters(), tied.weight_decay_mask()) if d}
        self.assertNotIn(id(tied.embedding.token_embedding.weights), decayed)

    def test_gradient_of_the_shared_matrix_matches_finite_differences(self):
        model = make_model(True)
        model.set_training(False)
        inputs, targets = batch()
        weights = model.embedding.token_embedding.weights

        def loss_value():
            with no_grad():
                return float(sparse_cross_entropy(model(inputs), targets).data)

        loss = sparse_cross_entropy(model(inputs), targets)
        loss.backward()
        analytic = weights.grad.copy()
        step = 1e-3
        # Token 3 is read by the embedding and scored by the output layer.
        for row, column in ((3, 0), (3, 5), (int(inputs[0, 0]), 2)):
            original = weights.data[row, column]
            weights.data[row, column] = original + step
            plus = loss_value()
            weights.data[row, column] = original - step
            minus = loss_value()
            weights.data[row, column] = original
            numeric = (plus - minus) / (2 * step)
            self.assertAlmostEqual(analytic[row, column], numeric, delta=5e-4)

    def test_checkpoint_keeps_the_tying(self):
        model = make_model(True)
        tokenizer = Tokenizer()
        tokenizer.char_to_id = {chr(97 + i): i for i in range(11)}
        tokenizer.id_to_char = {i: c for c, i in tokenizer.char_to_id.items()}
        tokenizer.vocab_size = 11
        inputs, _ = batch()
        with tempfile.TemporaryDirectory() as folder:
            save_checkpoint(model, tokenizer, folder)
            config = json.loads(Path(folder, "config.json").read_text())
            self.assertIs(config["tie_embeddings"], True)
            loaded, _ = load_checkpoint(folder)
            untied_folder = Path(folder, "untied")
            save_checkpoint(make_model(False), tokenizer, untied_folder)
            untied_config = json.loads((untied_folder / "config.json").read_text())
        self.assertNotIn("tie_embeddings", untied_config)  # old format unchanged
        self.assertTrue(loaded.tie_embeddings)
        self.assertIs(loaded.lm_head.embedding, loaded.embedding.token_embedding)
        with no_grad():
            np.testing.assert_allclose(loaded(inputs).data, model(inputs).data, atol=1e-6)

    def test_two_devices_train_a_tied_model_like_one(self):
        single_model = make_model(True)
        parallel_model = copy.deepcopy(single_model)
        single_model.dropout = parallel_model.dropout = 0.0
        single = GPTTrainer(single_model, AdamW(single_model.parameters(), 1e-2), 1.0)
        parallel = GPTTrainer(
            parallel_model, AdamW(parallel_model.parameters(), 1e-2), 1.0,
            data_parallel=DataParallel(parallel_model, 2),
        )
        self.assertTrue(parallel.data_parallel.replicas[1].tie_embeddings)
        for seed in range(3):
            inputs, targets = batch(seed)
            expected = single.train_step(inputs, targets)
            got = parallel.train_step(inputs, targets)
            self.assertAlmostEqual(got[0], expected[0], places=5)
        np.testing.assert_allclose(
            parallel_model.embedding.token_embedding.weights.data,
            single_model.embedding.token_embedding.weights.data,
            rtol=1e-4, atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
