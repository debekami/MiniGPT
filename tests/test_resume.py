"""Resume/logging tests. train_step and evaluate are stubs: nothing is trained."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import train_model
from minigpt.autograd.tensor_optim import AdamW
from minigpt.autograd import xp as backend
from minigpt.data.corpus import Corpus
from minigpt.data.dataloader import DataLoader
from minigpt.data.dataset import TextDataset
from minigpt.models.gpt import GPT
from minigpt.serialization import checkpoint
from minigpt.tokenizer.character import Tokenizer
from minigpt.training.early_stopping import EarlyStopping
from minigpt.training.gpt_trainer import GPTTrainer


class Interrupted(Exception):
    pass


class StubTrainer(GPTTrainer):
    def __init__(self, model, optimizer, stop_after=None):
        super().__init__(model, optimizer)
        self.seen = []
        self.stop_after = stop_after

    def train_step(self, inputs, targets, defer_metrics=False, target_mask=None):
        if self.stop_after is not None and len(self.seen) == self.stop_after:
            raise Interrupted
        self.seen.append(inputs[:, 0].tolist())
        return np.float32(1.5), 1, targets.size

    def evaluate(self, dataloader):
        return {"loss": 2.0, "accuracy": 0.5, "perplexity": 7.4}


def make_model():
    return GPT(vocab_size=64, context_length=4, embedding_dim=4, num_heads=2,
               num_layers=1)


def make_loader():
    return DataLoader(TextDataset(list(range(44)), 4, stride=2), batch_size=2)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = temporary.name

    def fit(self, trainer, **kwargs):
        loader = make_loader()
        options = dict(
            epochs=2, validation_loader=loader, tokenizer=Tokenizer(),
            resume_checkpoint_path=self.path, early_stopping=EarlyStopping(),
            log_every=2, save_every=3, shuffle_seed=42,
            checkpoint_metadata={"corpus_digest": "abc"},
        )
        options.update(kwargs)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            trainer.fit(loader, **options)
        return output.getvalue()

    def test_interrupted_epoch_resumes_at_the_saved_batch(self):
        model = make_model()
        full = StubTrainer(model, AdamW(model.parameters()))
        self.fit(full)
        self.assertEqual(len(full.seen), 20)

        # Interrupted in epoch 2 after 8 of 10 batches; last save was batch 6.
        broken = StubTrainer(model, AdamW(model.parameters()), stop_after=18)
        with self.assertRaises(Interrupted):
            self.fit(broken)
        model, tokenizer, optimizer, epoch, state = (
            checkpoint.load_training_checkpoint(self.path, return_metadata=True)
        )
        self.assertEqual((epoch, state["batch_in_epoch"]), (1, 6))
        self.assertEqual(state["corpus_digest"], "abc")
        self.assertEqual(state["best_val_loss"], 2.0)

        start_batch = train_model.resolve_start_batch(state, len(make_loader()))
        resumed = StubTrainer(model, optimizer)
        self.fit(resumed, epochs=1, start_epoch=epoch, start_batch=start_batch,
                 early_stopping_state=state["early_stopping"])
        self.assertEqual(resumed.seen, full.seen[16:])

    def test_finished_epoch_has_no_mid_epoch_position(self):
        model = make_model()
        self.fit(StubTrainer(model, AdamW(model.parameters())))
        state = json.loads(Path(self.path, "training.json").read_text())
        self.assertNotIn("batch_in_epoch", state)
        self.assertEqual(state["epoch"], 2)

    def test_step_logs_are_printed(self):
        model = make_model()
        output = self.fit(StubTrainer(model, AdamW(model.parameters())), epochs=1)
        self.assertEqual(output.count("s/krok"), 5)
        self.assertEqual(output.count("zapisano checkpoint"), 3)
        self.assertIn("loss 1.5000", output)

    def test_mid_epoch_validation_saves_the_best_model(self):
        model = make_model()
        trainer = StubTrainer(model, AdamW(model.parameters()))
        losses = iter([3.0, 4.0, 2.0])
        best = Path(self.path) / "best"
        saved = []
        original = checkpoint.save_checkpoint
        with (
            mock.patch.object(trainer, "evaluate", lambda _: {
                "loss": next(losses), "accuracy": 0.5, "perplexity": 7.0}),
            mock.patch("minigpt.training.gpt_trainer.save_checkpoint",
                       lambda *a: (saved.append(a[2]), original(*a))),
        ):
            output = self.fit(trainer, epochs=1, eval_every=4,
                              checkpoint_path=str(best))
        # Steps 4 and 8, then the end of the epoch; step 8 is worse.
        self.assertEqual(output.count("WALIDACJA"), 2)
        self.assertEqual(len(saved), 2)

    def test_failed_save_keeps_the_previous_checkpoint(self):
        model = make_model()
        optimizer = AdamW(model.parameters())
        checkpoint.save_training_checkpoint(model, Tokenizer(), optimizer, 1, self.path)
        before = {p.name: p.read_bytes() for p in Path(self.path).iterdir()}
        original = np.savez
        calls = []

        def failing(file, **arrays):
            calls.append(file)
            if len(calls) == 2:
                raise OSError("disk full")
            original(file, **arrays)

        model.parameters()[0].data += 1
        with mock.patch("numpy.savez", failing), self.assertRaises(OSError):
            checkpoint.save_training_checkpoint(
                model, Tokenizer(), optimizer, 2, self.path
            )
        after = {p.name: p.read_bytes() for p in Path(self.path).iterdir()}
        self.assertEqual(after, before)

    def test_progress_is_restored_only_for_the_same_corpus(self):
        state = {
            "best_val_loss": 2.0,
            "early_stopping": {"patience": 9, "min_delta": 0.0, "best_loss": 2.0,
                               "counter": 3, "should_stop": True},
            "batch_in_epoch": 6, "batches_per_epoch": 10, "shuffle_seed": 42,
        }
        best, stopping, progress = train_model.restore_training_progress(
            state, "abc", "abc", False
        )
        self.assertEqual(best, 2.0)
        self.assertEqual(stopping["patience"], train_model.EARLY_STOPPING_PATIENCE)
        self.assertEqual((stopping["counter"], stopping["should_stop"]), (0, False))
        self.assertEqual(train_model.resolve_start_batch(progress, 10), 6)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(train_model.resolve_start_batch(progress, 11), 0)
        for arguments in (("abc", "xyz", False), ("abc", "abc", True)):
            self.assertEqual(
                train_model.restore_training_progress(state, *arguments),
                (None, None, {}),
            )

    def test_legacy_checkpoint_without_early_stopping(self):
        state = {"best_val_loss": 2.26, "early_stopping": None}
        best, stopping, progress = train_model.restore_training_progress(
            state, "abc", "abc", False
        )
        self.assertEqual((best, stopping), (2.26, None))
        self.assertEqual(train_model.resolve_start_batch(progress, 10), 0)


    def test_continue_uses_configured_learning_rate(self):
        # Runs main("continue") up to fit(), which is mocked out.
        model = make_model()
        base = Path(self.path) / "model"
        optimizer = AdamW(model.parameters(), learning_rate=0.5)
        tokenizer = mock.Mock(vocab_size=64)
        tokenizer.save.return_value = {
            "type": "char", "char_to_id": {chr(65 + i): i for i in range(64)},
        }
        digest = "abc"
        checkpoint.save_checkpoint(model, tokenizer, base)
        checkpoint.save_training_checkpoint(
            model, tokenizer, optimizer, 1, base / "resume", best_val_loss=2.0,
            early_stopping=EarlyStopping(),
            extra_metadata={"corpus_digest": digest},
        )
        tokens = np.arange(44, dtype=np.uint16)
        captured = {}

        def fake_fit(trainer, loader, **kwargs):
            captured.update(kwargs, lr=trainer.optimizer.learning_rate)
            raise Interrupted

        with (
            mock.patch.multiple(
                train_model, USE_GPU=False, CHECKPOINT_PATH=str(base),
                CONTEXT_LENGTH=4, DATASET_STRIDE=2, LEARNING_RATE=0.01,
                prepare_data=lambda tokenizer: Corpus(
                    tokenizer, tokens, tokens, digest
                ),
            ),
            mock.patch.object(GPTTrainer, "fit", fake_fit),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(Interrupted),
        ):
            train_model.main(["continue"])
        self.assertEqual(captured["lr"], 0.01)
        self.assertEqual(captured["best_val_loss"], 2.0)
        self.assertIsNotNone(captured["early_stopping_state"])
        self.assertEqual(captured["start_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
