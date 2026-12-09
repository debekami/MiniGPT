import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.data.chat_sft import key, small_talk_rows
from minigpt.data.intents_sft import intent_rows, load_intents, with_opener

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluation_prompts():
    path = PROJECT_ROOT / "evaluation" / "questions.jsonl"
    with path.open(encoding="utf-8") as file:
        return [json.loads(line)["prompt"] for line in file if line.strip()]


class IntentDataTests(unittest.TestCase):
    def test_files_parse_into_many_situations(self):
        intents = load_intents()
        self.assertGreaterEqual(len(intents), 150)
        for intent in intents:
            self.assertGreaterEqual(len(intent["prompts"]), 4, intent["prompts"][:2])
            self.assertGreaterEqual(len(intent["answers"]), 1)
            for answer in intent["answers"]:
                self.assertTrue(answer[:1].isupper(), answer)
                self.assertIn(answer[-1], ".!?", answer)
                # Short answers: the model is small and the evaluation
                # rejects rambling.
                self.assertLessEqual(len(answer), 160, answer)

    def test_no_message_appears_in_two_situations(self):
        seen = {}
        for intent in load_intents():
            for prompt in intent["prompts"]:
                self.assertNotIn(
                    key(prompt), seen, f"{prompt!r} is also in {seen.get(key(prompt))!r}"
                )
                seen[key(prompt)] = intent["prompts"][0]

    def test_evaluation_questions_are_never_trained_on(self):
        evaluation = {key(prompt) for prompt in evaluation_prompts()}
        training, validation = intent_rows(excluded=evaluation_prompts())
        for row in training + validation:
            self.assertNotIn(key(row["prompt"]), evaluation, row["prompt"])
        # Even without the exclusion the files hold none of them.
        for intent in load_intents():
            for prompt in intent["prompts"]:
                self.assertNotIn(key(prompt), evaluation, prompt)


class IntentRowsTests(unittest.TestCase):
    def write(self, folder, name, text):
        Path(folder, name).write_text(text, encoding="utf-8")

    def test_held_out_messages_never_reach_training(self):
        training, validation = intent_rows()
        self.assertGreater(len(validation), 50)
        held = {key(row["prompt"]) for row in validation}
        self.assertFalse(held & {key(row["prompt"]) for row in training})

    def test_repeats_and_answers_per_message(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write(folder, "a.txt", "# comment\nA1 | A2 | A3\nX. | Y.\n\nB1 | B2\nZ.\n")
            training, validation = intent_rows(repeats=3, directory=folder)
        self.assertEqual(validation, [])  # too few messages to hold any out
        self.assertEqual(len(training), 5 * 3)
        answers = {row["prompt"]: row["answer"] for row in training[::3]}
        self.assertEqual(answers, {"A1": "X.", "A2": "Y.", "A3": "X.", "B1": "Z.", "B2": "Z."})
        # Every message keeps a single answer in all its spellings.
        by_key = {}
        for row in training:
            by_key.setdefault(key(row["prompt"]), set()).add(row["answer"])
        self.assertTrue(all(len(found) == 1 for found in by_key.values()))

    def test_excluded_and_duplicate_messages_are_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write(folder, "a.txt", "Cześć! | Hej\nX.\n\nczesc | Inne\nY.\n")
            training, _ = intent_rows(excluded=["hej"], repeats=1, directory=folder)
        self.assertEqual(
            [(row["prompt"], row["answer"]) for row in training],
            [("Cześć!", "X."), ("Inne", "Y.")],
        )

    def test_broken_block_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write(folder, "a.txt", "A | B\n")
            with self.assertRaisesRegex(ValueError, "a.txt, blok 1"):
                load_intents(folder)

    def test_opener_keeps_the_sentence_readable(self):
        rng = random.Random(0)
        results = {with_opener("Jestem zmęczony.", rng) for _ in range(50)}
        self.assertIn("Słuchaj, jestem zmęczony.", results)
        self.assertIn("Wiesz co? Jestem zmęczony.", results)
        self.assertIn("No więc jestem zmęczony.", results)

    def test_small_talk_answers_win_over_intents(self):
        small_talk = small_talk_rows()
        training, validation = intent_rows(
            excluded=[row["prompt"] for row in small_talk]
        )
        taught = {key(row["prompt"]) for row in small_talk}
        for row in training + validation:
            self.assertNotIn(key(row["prompt"]), taught)


if __name__ == "__main__":
    unittest.main()
