"""Arithmetic data, SFT mixing and evaluation. Nothing is trained."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import train_model
from minigpt import evaluation
from minigpt.autograd import xp as backend
from minigpt.autograd.grad_mode import no_grad
from minigpt.autograd.tensor_losses import sparse_cross_entropy
from minigpt.data.instruction_dataset import InstructionDataLoader, InstructionDataset
from minigpt.data.math_sft import compute, generate_math_rows, is_held_out, plural
from minigpt.generation.generator import generate
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint, save_checkpoint
from minigpt.tokenizer.bpe import BPETokenizer
from minigpt.training.gpt_trainer import GPTTrainer

CALCULATION = re.compile(r"^(\d+) ([-+*/]) (\d+) = (\d+)\.")


def make_tokenizer():
    tokenizer = BPETokenizer()
    tokenizer.fit_chunks("Ile to 1945 i 1945, kot ma 2024 lata. " * 9, 290)
    return tokenizer


class MathRowsTests(unittest.TestCase):
    def test_every_answer_is_right_and_matches_its_question(self):
        rows = generate_math_rows(5000)
        for row in rows:
            a, sign, b, result = CALCULATION.match(row["answer"]).groups()
            self.assertEqual(compute(sign, int(a), int(b)), int(result))
            self.assertEqual(re.findall(r"\d+", row["prompt"])[:2], [a, b])
        self.assertEqual(rows, generate_math_rows(5000))
        self.assertTrue({"+", "-", "*", "/"} <= {
            CALCULATION.match(row["answer"])[2] for row in rows})

    def test_held_out_calculations_are_never_trained_and_always_evaluated(self):
        trained = {
            CALCULATION.match(row["answer"]).groups()[:3]
            for row in generate_math_rows(30_000)
        }
        self.assertFalse(any(is_held_out(s, int(a), int(b)) for a, s, b in trained))
        for question in evaluation.build_math_questions():
            a, sign, b = re.search(r"(\d+) (.) (\d+)", question["prompt"]).groups()
            self.assertEqual(question["number"], compute(sign, int(a), int(b)))
            if sign in "+-":
                self.assertNotIn((a, sign, b), trained)

    def test_polish_plurals(self):
        forms = ("a", "b", "c")
        for count, form in ((0, "c"), (1, "a"), (2, "b"), (5, "c"), (12, "c"), (22, "b")):
            self.assertEqual(plural(count, forms), form)


class SingleDigitTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)

    def test_digits_stand_alone_and_survive_saving(self):
        tokenizer = make_tokenizer()
        joined = tokenizer.encode("1945")
        size = tokenizer.vocab_size
        tokenizer.use_single_digits()
        self.assertLess(len(joined), 4)
        self.assertEqual(len(tokenizer.encode("1945")), 4)
        self.assertEqual(tokenizer.vocab_size, size)
        restored = BPETokenizer.load(json.loads(json.dumps(tokenizer.save())))
        text = "Ile to 1945 + 37? ½²"
        self.assertEqual(restored.encode(text), tokenizer.encode(text))
        self.assertEqual(restored.decode(restored.encode(text)), text)
        with self.assertRaises(ValueError):
            BPETokenizer().use_single_digits()

    def test_repeated_digits_are_not_penalized(self):
        tokenizer = make_tokenizer()
        tokenizer.use_single_digits()
        token, = tokenizer.encode("0")

        class Model:
            context_length = 64

            def set_training(self, mode):
                pass

            def __call__(self, inputs):
                logits = np.zeros((1, inputs.shape[1], tokenizer.vocab_size))
                logits[..., token] = 0.5
                return mock.Mock(data=logits)

        text = generate(Model(), tokenizer, "x", max_new_tokens=8, repetition_penalty=5.0)
        self.assertEqual(text, "x" + "0" * 8)

    def test_trimmed_batch_has_the_same_loss(self):
        tokenizer = make_tokenizer()
        rows = [{"prompt": "Ile", "answer": "2"}, {"prompt": "kot", "answer": "ma kot"}]
        dataset = InstructionDataset(rows, tokenizer, 64)
        (inputs, targets, mask), = InstructionDataLoader(dataset, 2, shuffle=False)
        self.assertLess(inputs.shape[1], 64)
        np.random.seed(0)
        model = GPT(tokenizer.vocab_size, 64, 8, 2, 1)
        full = [np.stack(part) for part in zip(*dataset.samples)]
        with no_grad():
            trimmed_loss = sparse_cross_entropy(model(inputs), targets, mask=mask)
            full_loss = sparse_cross_entropy(model(full[0]), full[1], mask=full[2])
        self.assertAlmostEqual(float(trimmed_loss.data), float(full_loss.data), places=5)
        self.assertEqual(mask.sum(), full[2].sum())


class FinetuneSetupTests(unittest.TestCase):
    def setUp(self):
        backend.set_gpu(False)

    def test_validation_prompts_are_not_trained(self):
        chat = [{"prompt": f"Pytanie {i % 40}", "answer": f"o{i}"} for i in range(80)]
        chat.append({"prompt": next(
            f"Ile to {a} + 1?" for a in range(999) if is_held_out("+", a, 1)
        ), "answer": "x"})
        with mock.patch.multiple(train_model, FINETUNE_MATH_EXAMPLES=100):
            training, validation = train_model.mix_sft_rows(chat)
        seen = {row["prompt"] for row in training}
        chat_validation = [r for r in validation if r["prompt"].startswith("Pytanie")]
        self.assertTrue(chat_validation)
        self.assertFalse(seen & {row["prompt"] for row in chat_validation})
        self.assertNotIn(chat[-1]["prompt"], seen)

    def test_finetune_runs_up_to_training_and_saves_single_digits(self):
        with tempfile.TemporaryDirectory() as folder:
            base, output = Path(folder, "base"), Path(folder, "sft")
            data = Path(folder, "my_sft.jsonl")
            data.write_text("".join(
                json.dumps({"prompt": f"kot {i}", "answer": "Ile"}) + "\n"
                for i in range(20)
            ), encoding="utf-8")
            tokenizer = make_tokenizer()
            save_checkpoint(GPT(tokenizer.vocab_size, 128, 8, 2, 1), tokenizer, base)
            captured = {}

            def fake_fit(trainer, loader, **kwargs):
                captured.update(kwargs, batches=len(loader))
                captured["rates"] = [
                    kwargs["lr_schedule"](t) for t in range(3 * len(loader))
                ]
                next(iter(loader))
                save_checkpoint(trainer.model, kwargs["tokenizer"], output)
                return {}

            printed = io.StringIO()
            with (
                mock.patch.multiple(
                    train_model, USE_GPU=False, CHECKPOINT_PATH=str(base),
                    FINETUNE_CHECKPOINT_PATH=str(output),
                    FINETUNE_DATASET_ID=str(data), FINETUNE_CONTEXT_LENGTH=128,
                    FINETUNE_MATH_EXAMPLES=200,
                ),
                mock.patch.object(GPTTrainer, "fit", fake_fit),
                contextlib.redirect_stdout(printed),
            ):
                train_model.run_finetune()
            _, saved = load_checkpoint(str(output))
        self.assertTrue(saved.single_digits)
        self.assertAlmostEqual(max(captured["rates"]), 2e-4)
        self.assertIn("Ile to 12 + 7?", printed.getvalue())


class EvaluationTests(unittest.TestCase):
    def test_scoring(self):
        number = {"number": 85}
        for answer, passed in (
            ("37 + 48 = 85.", True), ("85", True), ("37 + 48 = 86.", False),
            ("37 + 48 = 85. Masz 85 jabłek.", True), ("nie wiem", False),
        ):
            self.assertEqual(evaluation.score_answer(number, answer), passed, answer)
        words = {"expect": ["pa", "miłego"]}
        self.assertFalse(evaluation.score_answer(words, "Pa!", finished=False))
        for answer, passed in (
            ("Pa!", True), ("Miłego dnia", True), ("lampa", False), ("", False),
            ("pa pa pa pa", False), ("pa " + "x" * 300, False),
        ):
            self.assertEqual(evaluation.score_answer(words, answer), passed, answer)

    def test_question_file_is_valid_and_report_is_saved(self):
        questions = evaluation.load_questions(evaluation.DEFAULT_QUESTIONS)
        self.assertGreater(len(questions), 100)
        self.assertEqual(len({q["prompt"] for q in questions}), len(questions))
        results = evaluation.evaluate(lambda prompt: ("Nie wiem.", True), questions)
        summary = evaluation.summarize(results)
        self.assertEqual(sum(total for _, total in summary.values()), len(questions))
        with tempfile.TemporaryDirectory() as folder:
            for _ in range(2):
                report = evaluation.save_report(folder, "m", results, summary)
            self.assertIn("Nie wiem.", report.read_text(encoding="utf-8"))
            history = Path(folder, "history.csv").read_text(encoding="utf-8")
        self.assertEqual(history.count("date,"), 1)
        self.assertEqual(history.count("wiedza"), 2)


if __name__ == "__main__":
    unittest.main()
