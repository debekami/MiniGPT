import tempfile
import unittest

import numpy as np

from minigpt.autograd.amp import GradScaler, autocast
from minigpt.autograd.grad_mode import no_grad
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Linear
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.autograd.tensor_optim import SGD, AdamW
from minigpt.generation.sampling import sample_token
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint, save_checkpoint
from minigpt.tokenizer.character import Tokenizer
from minigpt.training.data_parallel import DataParallel
from minigpt.training.gpt_trainer import GPTTrainer
from minigpt.transformer.rope import rope_tables

VOCAB = 13
CONTEXT = 8


def rope_model(seed=0, **options):
    np.random.seed(seed)
    return GPT(VOCAB, CONTEXT, embedding_dim=16, num_heads=2, num_layers=2,
               positional="rope", **options)


def batch(seed, rows=4, length=CONTEXT):
    rng = np.random.default_rng(seed)
    inputs = rng.integers(0, VOCAB, size=(rows, length))
    targets = rng.integers(0, VOCAB, size=(rows, length))
    return inputs, targets


def copy_weights(source, target):
    for a, b in zip(source.parameters(), target.parameters()):
        b.data[...] = a.data


class RopeTests(unittest.TestCase):
    def test_rope_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(1)
        data = rng.normal(size=(1, 3, 8))
        upstream = rng.normal(size=(1, 3, 8))
        cos, sin = rope_tables(4, 2, 3, np.float64)

        tensor = Tensor(data.copy())
        (tensor.rope(cos, sin, 2) * upstream).sum().backward()
        for index in np.ndindex(data.shape):
            sides = []
            for step in (1e-6, -1e-6):
                moved = data.copy()
                moved[index] += step
                sides.append(float(np.sum(Tensor(moved).rope(cos, sin, 2).data * upstream)))
            numeric = (sides[0] - sides[1]) / 2e-6
            self.assertAlmostEqual(float(tensor.grad[index]), numeric, places=6)

    def test_scores_depend_only_on_the_distance(self):
        rng = np.random.default_rng(2)
        query = rng.normal(size=(1, 1, 8))
        key = rng.normal(size=(1, 1, 8))

        def score(m, n):
            q = Tensor(query).rope(*rope_tables(8, m, 1, np.float64), 1).data
            k = Tensor(key).rope(*rope_tables(8, n, 1, np.float64), 1).data
            return float(np.sum(q * k))

        self.assertAlmostEqual(score(5, 2), score(13, 10), places=10)
        self.assertNotAlmostEqual(score(5, 2), score(5, 4), places=3)

    def test_rope_model_has_no_position_table(self):
        np.random.seed(0)
        learned = GPT(VOCAB, CONTEXT, 16, 2, 2)
        rope = rope_model()
        difference = sum(p.data.size for p in learned.parameters()) - sum(
            p.data.size for p in rope.parameters()
        )
        self.assertEqual(difference, CONTEXT * 16)
        with self.assertRaises(ValueError):
            GPT(VOCAB, CONTEXT, 16, 2, 2, positional="sinus")

    def test_kv_cache_matches_full_forward(self):
        model = rope_model()
        model.set_training(False)
        tokens = np.array([[1, 4, 2, 7, 3, 9]])
        with no_grad():
            full = model(tokens).data
            cache = model.new_cache()
            model(tokens[:, :3], cache)
            steps = [model(tokens[:, i:i + 1], cache).data[0, -1] for i in range(3, 6)]
        np.testing.assert_allclose(np.stack(steps), full[0, 3:], atol=1e-5)

    def test_rope_model_learns_and_round_trips_through_a_checkpoint(self):
        model = rope_model()
        optimizer = AdamW(model.parameters(), learning_rate=0.01)
        trainer = GPTTrainer(model, optimizer)
        inputs, targets = batch(3)
        first = trainer.train_step(inputs, targets)[0]
        for _ in range(30):
            last = trainer.train_step(inputs, targets)[0]
        self.assertLess(last, first * 0.7)

        tokenizer = Tokenizer()
        tokenizer.char_to_id = {chr(97 + i): i for i in range(VOCAB)}
        tokenizer.id_to_char = {i: c for c, i in tokenizer.char_to_id.items()}
        tokenizer.vocab_size = VOCAB
        with tempfile.TemporaryDirectory() as path:
            save_checkpoint(model, tokenizer, path)
            loaded, _ = load_checkpoint(path)
        self.assertEqual(loaded.positional, "rope")
        model.set_training(False)
        loaded.set_training(False)
        with no_grad():
            np.testing.assert_allclose(loaded(inputs).data, model(inputs).data, atol=1e-6)


class MixedPrecisionTests(unittest.TestCase):
    def test_linear_computes_in_float16_and_keeps_float32_gradients(self):
        np.random.seed(0)
        layer = Linear(8, 4)
        inputs = Tensor(np.random.randn(2, 3, 8).astype(np.float32))
        with autocast():
            output = layer(inputs)
        self.assertEqual(output.data.dtype, np.float16)
        output.sum().backward()
        self.assertEqual(layer.weights.data.dtype, np.float32)
        self.assertEqual(layer.weights.grad.dtype, np.float32)
        self.assertEqual(inputs.grad.dtype, np.float32)
        reference = inputs.data.reshape(-1, 8).sum(axis=0)[:, None]
        np.testing.assert_allclose(
            layer.weights.grad, np.repeat(reference, 4, axis=1), rtol=1e-2
        )

    def test_loss_and_gradients_are_close_to_float32(self):
        model = rope_model()
        inputs, targets = batch(4)
        losses, gradients = [], []
        for enabled in (False, True):
            for parameter in model.parameters():
                parameter.zero_grad()
            with autocast(enabled):
                loss = sparse_cross_entropy(model(inputs), targets)
            loss.backward(1024.0)
            losses.append(float(loss.data))
            gradients.append(np.concatenate(
                [p.grad.ravel() / 1024.0 for p in model.parameters()]
            ))
        self.assertAlmostEqual(losses[0], losses[1], places=2)
        cosine = gradients[0] @ gradients[1] / (
            np.linalg.norm(gradients[0]) * np.linalg.norm(gradients[1])
        )
        self.assertGreater(cosine, 0.999)

    def test_training_with_mixed_precision_lowers_the_loss(self):
        model = rope_model(dropout=0.1)
        trainer = GPTTrainer(
            model, AdamW(model.parameters(), learning_rate=0.01),
            max_grad_norm=1.0, mixed_precision=True,
        )
        inputs, targets = batch(5)
        # The first steps may overflow float16 (the scaler then skips them).
        with np.errstate(over="ignore", invalid="ignore"):
            first = trainer.train_step(inputs, targets)[0]
            for _ in range(30):
                last = trainer.train_step(inputs, targets)[0]
        self.assertLess(last, first * 0.7)
        for parameter in model.parameters():
            self.assertEqual(parameter.data.dtype, np.float32)

    def test_overflow_skips_the_step_and_lowers_the_scale(self):
        model = rope_model()
        optimizer = AdamW(model.parameters(), learning_rate=0.01)
        scaler = GradScaler(init_scale=1e30)  # float16 gradients overflow
        trainer = GPTTrainer(model, optimizer, mixed_precision=True, grad_scaler=scaler)
        before = [p.data.copy() for p in model.parameters()]
        inputs, targets = batch(6)
        with np.errstate(over="ignore", invalid="ignore"):
            trainer.train_step(inputs, targets)
        self.assertIsNone(trainer.last_grad_norm)
        self.assertEqual(optimizer.t, 0)
        self.assertEqual(scaler.skipped_steps, 1)
        self.assertEqual(scaler.scale, 5e29)
        for parameter, data in zip(model.parameters(), before):
            np.testing.assert_array_equal(parameter.data, data)

    def test_scale_grows_after_good_steps(self):
        scaler = GradScaler(init_scale=8.0, growth_interval=2)
        self.assertTrue(scaler.update(np.float32(1.0)))
        self.assertTrue(scaler.update(np.float32(1.0)))
        self.assertEqual(scaler.scale, 16.0)
        self.assertFalse(scaler.update(np.float32(np.inf)))
        self.assertEqual(scaler.scale, 8.0)


class AccumulationTests(unittest.TestCase):
    def masked_batches(self):
        inputs, targets = batch(7, rows=6)
        mask = np.zeros(targets.shape, dtype=np.float32)
        mask[0, 2:] = 1  # uneven: the first half has fewer tokens
        mask[3:, 1:] = 1
        mask[5, :] = 1
        return inputs, targets, mask

    def test_accumulated_step_equals_one_step_on_the_whole_batch(self):
        inputs, targets, mask = self.masked_batches()
        whole, split = rope_model(), rope_model(seed=9)
        copy_weights(whole, split)

        GPTTrainer(whole, SGD(whole.parameters(), 0.1)).train_step(
            inputs, targets, target_mask=mask
        )
        _loss, _correct, count = GPTTrainer(
            split, SGD(split.parameters(), 0.1), grad_accumulation_steps=2
        ).accumulated_train_step([
            (inputs[:3], targets[:3], mask[:3]),
            (inputs[3:], targets[3:], mask[3:]),
        ])
        self.assertEqual(count, int(mask.sum()))
        for a, b in zip(whole.parameters(), split.parameters()):
            np.testing.assert_allclose(a.data, b.data, atol=1e-6)

    def test_data_parallel_accumulation_equals_one_step(self):
        inputs, targets, mask = self.masked_batches()
        whole, split = rope_model(), rope_model(seed=9)
        copy_weights(whole, split)

        GPTTrainer(whole, SGD(whole.parameters(), 0.1)).train_step(
            inputs, targets, target_mask=mask
        )
        GPTTrainer(
            split, SGD(split.parameters(), 0.1),
            data_parallel=DataParallel(split, 2), grad_accumulation_steps=3,
        ).accumulated_train_step([
            (inputs[i:i + 2], targets[i:i + 2], mask[i:i + 2]) for i in (0, 2, 4)
        ])
        for a, b in zip(whole.parameters(), split.parameters()):
            np.testing.assert_allclose(a.data, b.data, atol=1e-6)

    def test_fit_makes_one_optimizer_step_per_group(self):
        class Loader:
            def __init__(self, batches):
                self.batches = batches

            def __len__(self):
                return len(self.batches)

            def __iter__(self):
                return iter(self.batches)

        model = rope_model()
        optimizer = AdamW(model.parameters(), learning_rate=0.001)
        trainer = GPTTrainer(model, optimizer, grad_accumulation_steps=2)
        trainer.fit(Loader([batch(i, rows=2) for i in range(5)]), epochs=1, verbose=False)
        self.assertEqual(optimizer.t, 3)  # 2 + 2 + 1


class TopPTests(unittest.TestCase):
    def test_only_the_nucleus_can_be_drawn(self):
        logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
        np.random.seed(0)
        drawn = {sample_token(logits, temperature=1.0, top_p=0.75) for _ in range(300)}
        self.assertEqual(drawn, {0, 1})
        drawn = {sample_token(logits, temperature=1.0, top_p=0.1) for _ in range(50)}
        self.assertEqual(drawn, {0})

    def test_top_p_one_changes_nothing_and_bad_values_fail(self):
        logits = np.log(np.array([0.4, 0.3, 0.2, 0.1]))
        np.random.seed(3)
        a = [sample_token(logits, 1.0, top_p=1.0) for _ in range(40)]
        np.random.seed(3)
        b = [sample_token(logits, 1.0) for _ in range(40)]
        self.assertEqual(a, b)
        for bad in (0, -0.1, 1.5, float("nan"), True, "0.9"):
            with self.assertRaises(ValueError):
                sample_token(logits, 1.0, top_p=bad)

    def test_top_k_and_top_p_together(self):
        logits = np.log(np.array([0.3, 0.3, 0.2, 0.2]))
        np.random.seed(1)
        drawn = {sample_token(logits, 1.0, top_k=3, top_p=0.99) for _ in range(300)}
        self.assertEqual(len(drawn), 3)


if __name__ == "__main__":
    unittest.main()
