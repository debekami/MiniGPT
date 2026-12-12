import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import train_model
from minigpt.data.anneal import (
    build_anneal_tokens,
    distinct_trigram_ratio,
    encode_dialogue,
    split_final_documents,
    split_on_eos,
)
from minigpt.data.corpus import Corpus
from minigpt.data.instruction_dataset import InstructionDataset
from minigpt.models.gpt import GPT
from minigpt.tokenizer.bpe import BPETokenizer
from minigpt.training.gpt_trainer import GPTTrainer

WORDS = [
    "kot", "pies", "dom", "las", "rzeka", "góra", "miasto", "okno", "stół",
    "drzewo", "słońce", "deszcz", "szkoła", "książka", "droga", "morze",
]


def make_tokenizer():
    rng = np.random.default_rng(0)
    text = [" ".join(rng.choice(WORDS, 30)) for _ in range(40)]
    tokenizer = BPETokenizer()
    tokenizer.fit_chunks(text, 300)
    return tokenizer


def make_corpus(tokenizer, documents=120, seed=1):
    rng = np.random.default_rng(seed)
    tokens = []
    for index in range(documents):
        if index % 5 == 0:  # spam: one phrase over and over
            text = " ".join(["kot pies"] * 40)
        else:
            text = " ".join(rng.choice(WORDS, rng.integers(20, 60)))
        tokens += tokenizer.encode(text) + [tokenizer.eos_id]
    return np.array(tokens, dtype=np.uint16)


class AnnealDataTests(unittest.TestCase):
    def test_filter_drops_short_and_repetitive_documents(self):
        eos = 99
        good = list(range(70)) + [eos]
        spam = [1, 2, 3] * 30 + [eos]
        short = [5, 6, 7] + [eos]
        tokens = np.array(good + spam + short, dtype=np.uint16)
        self.assertEqual(len(split_on_eos(tokens, eos)), 3)
        self.assertLess(distinct_trigram_ratio(spam), 0.1)
        result, stats = build_anneal_tokens(tokens, eos, [], dialogue_share=0)
        self.assertEqual(stats["kept_documents"], 1)
        np.testing.assert_array_equal(result, good)

    def test_dialogues_reach_their_share(self):
        eos = 99
        tokens = np.array((list(range(80)) + [eos]) * 10, dtype=np.uint16)
        dialogues = [[200, 201, eos], [202, eos]]
        result, stats = build_anneal_tokens(tokens, eos, dialogues, dialogue_share=0.2)
        share = stats["dialogue_tokens"] / result.size
        self.assertAlmostEqual(share, 0.2, delta=0.01)
        again, _ = build_anneal_tokens(tokens, eos, dialogues, dialogue_share=0.2)
        np.testing.assert_array_equal(result, again)  # same order every time

    def test_dialogues_are_written_like_fine_tuning(self):
        tokenizer = make_tokenizer()
        row = {"prompt": "kot pies", "answer": "<<2 + 3=5>>2 + 3 = 5."}
        dataset = InstructionDataset([row], tokenizer, 64)
        inputs, targets, _mask = dataset[0]
        sft_tokens = [int(inputs[0]), *map(int, targets)]
        expected = encode_dialogue(row, tokenizer)
        self.assertEqual(sft_tokens[:len(expected)], expected)


class FinalDocumentsTests(unittest.TestCase):
    def test_every_kth_document_of_the_whole_corpus(self):
        # eos = 0; the last document has no EOS of its own.
        tokens = np.array([1, 2, 0, 3, 0, 4, 5, 6, 0, 7, 0, 8, 9], dtype=np.uint16)
        main, final = split_final_documents(tokens, 0, 0.5)
        self.assertEqual(main.tolist(), [1, 2, 0, 4, 5, 6, 0, 8, 9])
        self.assertEqual(final.tolist(), [3, 0, 7, 0])
        self.assertEqual(main.dtype, tokens.dtype)

    def test_final_documents_come_from_the_whole_stream(self):
        documents = [np.append(np.full(5, i + 1), 0) for i in range(100)]
        tokens = np.concatenate(documents).astype(np.uint16)
        main, final = split_final_documents(tokens, 0, 0.1)
        self.assertEqual(len(main) + len(final), len(tokens))
        firsts = [piece[0] for piece in split_on_eos(final, 0)]
        self.assertEqual(firsts, list(range(10, 101, 10)))

    def test_without_eos_the_last_part_is_used(self):
        tokens = np.arange(1, 11)
        main, final = split_final_documents(tokens, None, 0.2)
        self.assertEqual(final.tolist(), [9, 10])
        with self.assertRaises(ValueError):
            split_final_documents(tokens, 0, 0)


class FinalPhaseRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "model"
        self.tokenizer = make_tokenizer()
        self.train = make_corpus(self.tokenizer)
        self.validation = make_corpus(self.tokenizer, documents=10, seed=2)
        dialogue = encode_dialogue({"prompt": "kot", "answer": "pies"}, self.tokenizer)
        self.settings = mock.patch.multiple(
            train_model,
            USE_GPU=False, NUM_GPUS=1, MIXED_PRECISION=False,
            CHECKPOINT_PATH=str(self.path),
            CONTEXT_LENGTH=8, DATASET_STRIDE=8, BATCH_SIZE=4,
            FINAL_CONTEXT_LENGTH=16, FINAL_BATCH_SIZE=2, FINAL_PHASE_FRACTION=0.2,
            ANNEAL_MIN_DOCUMENT_TOKENS=8,
            EMBEDDING_DIM=16, NUM_HEADS=2, NUM_LAYERS=1,
            EPOCHS=1, WARMUP_STEPS=2, LOG_EVERY=0, SAVE_EVERY=3, EVAL_EVERY=0,
            prepare_data=lambda tokenizer=None: Corpus(
                self.tokenizer, self.train, self.validation, "digest"
            ),
            anneal_dialogues=lambda tokenizer: [dialogue] * 5,
            generate=lambda *args, **kwargs: "",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def run_main(self, mode):
        with self.settings, contextlib.redirect_stdout(io.StringIO()) as output:
            train_model.main([mode])
        return output.getvalue()

    def resume_state(self):
        resume = self.path / "resume"
        training = json.loads((resume / "training.json").read_text())
        optimizer = json.loads((resume / "optimizer.json").read_text())
        config = json.loads((resume / "config.json").read_text())
        return training, optimizer, config

    def test_two_phases_share_one_plan_and_end_on_the_long_context(self):
        output = self.run_main("new")
        training, optimizer, config = self.resume_state()
        plan = training["lr_plan"]
        self.assertGreater(plan["final_steps"], 0)
        self.assertEqual(optimizer["t"], plan["total_steps"])
        self.assertEqual(training["phase"], "final")
        self.assertEqual(config["context_length"], 16)
        self.assertEqual(config["positional"], "rope")
        best = json.loads((self.path / "config.json").read_text())
        self.assertEqual(best["context_length"], 16)
        self.assertIn("Faza końcowa (annealing): kontekst 8 -> 16", output)
        # Minimum learning rate at the very end of the plan.
        self.assertAlmostEqual(
            optimizer["learning_rate"],
            train_model.LEARNING_RATE * train_model.MIN_LR_RATIO,
            delta=train_model.LEARNING_RATE * 0.05,
        )

    def test_interrupted_final_phase_resumes_inside_it(self):
        class Interrupted(Exception):
            pass

        original = GPTTrainer.train_step
        calls = {"final": 0}

        def interrupting(trainer, inputs, *args, **kwargs):
            if np.asarray(inputs).shape[1] == 16:  # a final-phase batch
                calls["final"] += 1
                if calls["final"] == 5:
                    raise Interrupted
            return original(trainer, inputs, *args, **kwargs)

        with (
            mock.patch.object(GPTTrainer, "train_step", interrupting),
            self.assertRaises(Interrupted),
        ):
            self.run_main("new")
        training, optimizer, _config = self.resume_state()
        self.assertEqual((training["phase"], training["batch_in_epoch"]), ("final", 3))
        stopped_at = optimizer["t"]

        resumed = []

        def recording(trainer, inputs, *args, **kwargs):
            resumed.append(np.asarray(inputs).shape[1])
            return original(trainer, inputs, *args, **kwargs)

        with mock.patch.object(GPTTrainer, "train_step", recording):
            output = self.run_main("continue")
        self.assertIn("została faza końcowa", output)
        self.assertEqual(set(resumed), {16})  # no main-phase batch again
        training, optimizer, _config = self.resume_state()
        plan = training["lr_plan"]
        self.assertEqual(optimizer["t"], plan["total_steps"])
        self.assertEqual(stopped_at + len(resumed), plan["total_steps"])

    def test_learned_positions_keep_their_context(self):
        model = GPT(40, 8, 16, 2, 1)
        self.assertEqual(train_model.final_context_length(model), 8)


class SettingsTests(unittest.TestCase):
    def test_pretraining_and_fine_tuning_settings(self):
        np.random.seed(0)
        model = GPT(40, 8, 16, 2, 2, dropout=0.0)
        optimizer = train_model.make_optimizer(model, 1e-3)
        self.assertEqual((optimizer.beta2, optimizer.weight_decay), (0.95, 0.1))
        self.assertEqual(optimizer.decay_mask, model.weight_decay_mask())
        model.set_dropout(0.1)
        self.assertEqual({block.dropout for block in model.blocks}, {0.1})
        self.assertEqual(train_model.DROPOUT, 0.0)

    def test_residual_projections_start_smaller(self):
        np.random.seed(0)
        model = GPT(40, 8, 64, 4, 8)
        block = model.blocks[0]
        ratio = np.abs(block.attention.projection.weights.data).std() / np.abs(
            block.attention.query.weights.data
        ).std()
        self.assertAlmostEqual(ratio, 1 / 4, delta=0.03)  # 1 / sqrt(2 * 8)
        fc2 = block.feed_forward.fc2.weights.data
        limit = np.sqrt(6 / sum(fc2.shape))
        self.assertLessEqual(np.abs(fc2).max(), limit / 4 + 1e-6)


if __name__ == "__main__":
    unittest.main()
