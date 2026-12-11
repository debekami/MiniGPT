"""Answer statistics, token probabilities, ratings with export, and answering again."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from fastapi.testclient import TestClient

from minigpt.api import AppSettings, create_app
from minigpt.api.app import sft_rows
from minigpt.conversation import answer_token_details
from minigpt.generation.generator import generate, trace_entry
from minigpt.runtime import GenerationConfig
from minigpt.storage import ConcurrentConversationUpdateError, ConversationStore


class CharTokenizer:
    """One token per character; id is the code point."""

    vocab_size = 70_000
    eos_id = 0

    def encode(self, text):
        return [ord(char) for char in text]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


def char_trace(text, p=0.5):
    return [{"id": ord(char), "p": p, "top": [[ord(char), p], [ord("?"), 0.1]]} for char in text]


class TokenDetailsTests(unittest.TestCase):
    def test_pieces_make_up_the_shown_answer_exactly(self):
        trace = char_trace(" Tak.\n<|user|>: dalej")
        pieces = answer_token_details(CharTokenizer(), trace, "Tak.")
        self.assertEqual("".join(piece["text"] for piece in pieces), "Tak.")
        self.assertEqual(pieces[0]["top"], [["T", 0.5], ["?", 0.1]])

    def test_calculator_calls_are_left_out(self):
        text = " <<2+2=4>>2 + 2 = 4"
        trace = char_trace(text)
        # The calculator wrote "4>>": no probability.
        for index in range(text.index("4>>"), text.index("4>>") + 3):
            trace[index] = {"id": ord(text[index]), "p": None, "top": []}
        pieces = answer_token_details(CharTokenizer(), trace, "2 + 2 = 4")
        self.assertEqual("".join(piece["text"] for piece in pieces), "2 + 2 = 4")
        self.assertTrue(all(piece["p"] == 0.5 for piece in pieces))

    def test_a_character_split_over_tokens_belongs_to_the_last_one(self):
        class ByteTokenizer(CharTokenizer):
            def decode(self, tokens):
                return bytes(tokens).decode("utf-8", errors="replace")

        trace = [
            {"id": byte, "p": p, "top": []}
            for byte, p in zip(" ż".encode(), (0.9, 0.2, 0.7))
        ]
        pieces = answer_token_details(ByteTokenizer(), trace, "ż")
        self.assertEqual(pieces, [{"text": "ż", "p": 0.7, "top": []}])

    def test_unmatched_answer_gives_none(self):
        self.assertIsNone(answer_token_details(CharTokenizer(), char_trace(" a"), "b"))


class TraceTests(unittest.TestCase):
    def test_trace_entry_is_a_distribution_with_sorted_alternatives(self):
        entry = trace_entry(np.log([0.1, 0.6, 0.3]), 2)
        self.assertEqual(entry["id"], 2)
        self.assertAlmostEqual(entry["p"], 0.3)
        self.assertEqual([token for token, _ in entry["top"]], [1, 2, 0])

    def test_generate_traces_every_token_and_not_the_end(self):
        class Model:
            context_length = 8
            blocks = ()

            def __init__(self):
                self.step = 0

            def set_training(self, mode):
                pass

            def __call__(self, inputs):
                logits = np.zeros((1, inputs.shape[1], 3))
                logits[0, -1, [1, 1, 0][min(self.step, 2)]] = 5.0
                self.step += 1
                return SimpleNamespace(data=logits)

        tokenizer = SimpleNamespace(
            vocab_size=3, eos_id=0,
            encode=lambda text: [1] * len(text),
            decode=lambda tokens: "x" * len(tokens),
        )
        trace = []
        generate(Model(), tokenizer, "x", max_new_tokens=5, trace=trace)
        self.assertEqual([entry["id"] for entry in trace], [1, 1])
        self.assertGreater(trace[0]["p"], 0.9)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.store = ConversationStore(Path(self.folder.name) / "db.sqlite3")
        self.conversation = self.store.create_conversation()

    def tearDown(self):
        self.folder.cleanup()

    def test_stats_rating_and_correction_are_read_with_the_message(self):
        _, answer = self.store.add_message_pair(self.conversation.id, "Hej", "Cześć")
        self.store.record_message_stats(answer.id, 12, 340, [{"text": "Cześć", "p": 0.8, "top": []}])
        self.store.rate_message(answer.id, -1, "  Cześć! Co słychać?  ")
        saved = self.store.get_messages(self.conversation.id)[1]
        self.assertEqual((saved.output_tokens, saved.duration_ms, saved.has_token_details), (12, 340, True))
        self.assertEqual((saved.rating, saved.correction), (-1, "Cześć! Co słychać?"))
        self.assertEqual(self.store.get_token_details(answer.id)[0]["text"], "Cześć")
        self.store.rate_message(answer.id, None)
        self.assertIsNone(self.store.get_message(answer.id).rating)

    def test_rating_does_not_touch_the_conversation(self):
        user, answer = self.store.add_message_pair(self.conversation.id, "Hej", "Cześć")
        before = self.store.get_conversation(self.conversation.id).updated_at
        self.assertIsNone(self.store.rate_message(user.id, 1))
        self.store.rate_message(answer.id, 1)
        self.assertEqual(self.store.get_conversation(self.conversation.id).updated_at, before)

    def test_replacing_the_last_turn_is_all_or_nothing(self):
        self.store.add_message_pair(self.conversation.id, "1", "a")
        user, answer = self.store.add_message_pair(self.conversation.id, "2", "b")
        self.store.rate_message(answer.id, 1)
        with self.assertRaises(ConcurrentConversationUpdateError):
            self.store.replace_last_pair(self.conversation.id, (user.id - 2, answer.id - 2), "x", "y")
        updated_at = self.store.get_conversation(self.conversation.id).updated_at
        with self.assertRaises(ConcurrentConversationUpdateError):
            self.store.replace_last_pair(
                self.conversation.id, (user.id, answer.id), "x", "y", expected_updated_at="old"
            )
        self.assertEqual([m.content for m in self.store.get_messages(self.conversation.id)], ["1", "a", "2", "b"])
        self.store.replace_last_pair(
            self.conversation.id, (user.id, answer.id), "2!", "c", expected_updated_at=updated_at
        )
        messages = self.store.get_messages(self.conversation.id)
        self.assertEqual([m.content for m in messages], ["1", "a", "2!", "c"])
        self.assertIsNone(messages[-1].rating)
        self.assertEqual(self.store.rated_turns(), [])

    def test_export_rows_take_good_answers_and_corrections(self):
        _, first = self.store.add_message_pair(self.conversation.id, "Hej", "Cześć")
        _, second = self.store.add_message_pair(self.conversation.id, "2+2?", "5")
        _, third = self.store.add_message_pair(self.conversation.id, "Pa", "eee")
        self.store.rate_message(first.id, 1)
        self.store.rate_message(second.id, -1, "4")
        self.store.rate_message(third.id, -1)
        self.assertEqual(sft_rows(self.store.rated_turns()), [
            {"prompt": "Hej", "answer": "Cześć"},
            {"prompt": "2+2?", "answer": "4", "history": [["Hej", "Cześć", False]]},
        ])


class TracingRuntime:
    info: ClassVar[dict] = {
        "checkpoint_path": "x", "device": "cpu", "parameter_count": 1,
        "context_length": 512, "vocab_size": 70_000, "tokenizer_type": "char",
    }

    def __init__(self):
        self.tokenizer = CharTokenizer()
        self.generation = GenerationConfig(6, 0.0, 3)
        self.answers = iter(["Pierwsza", "Druga", "Trzecia"])

    def generate_text(self, prompt, generation=None, on_text=None, trace=None):
        continuation = f" {next(self.answers)}\n<|user|>: x"
        if trace is not None:
            trace += char_trace(continuation, 0.75)
        return prompt + continuation


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        settings = AppSettings(database_path=Path(self.folder.name) / "api.sqlite3")
        self.runtime = TracingRuntime()
        patcher = mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint", return_value=self.runtime
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(settings)).__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def tearDown(self):
        self.folder.cleanup()

    def send(self, conversation_id, message, **body):
        response = self.client.post(
            f"/api/conversations/{conversation_id}/chat", json={"message": message, **body}
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_answers_carry_stats_and_token_details(self):
        conversation = self.client.post("/api/conversations").json()["id"]
        answer = self.send(conversation, "Hej")["assistant_message"]
        self.assertEqual(answer["content"], "Pierwsza")
        self.assertEqual(answer["stats"]["output_tokens"], len(" Pierwsza\n<|user|>: x"))
        self.assertTrue(answer["stats"]["token_details"])
        tokens = self.client.get(f"/api/messages/{answer['id']}/tokens").json()["tokens"]
        self.assertEqual("".join(token["text"] for token in tokens), "Pierwsza")
        self.assertEqual(tokens[0]["p"], 0.75)
        self.assertEqual(self.client.get("/api/messages/999/tokens").status_code, 404)

    def test_the_last_turn_can_be_answered_again_or_edited(self):
        conversation = self.client.post("/api/conversations").json()["id"]
        missing = self.client.post(
            f"/api/conversations/{conversation}/chat",
            json={"message": "Hej", "replace_last_turn": True},
        )
        self.assertEqual(missing.status_code, 409)
        self.send(conversation, "Hej")
        self.send(conversation, "Hej", replace_last_turn=True)
        self.send(conversation, "Hejka", replace_last_turn=True)
        messages = self.client.get(f"/api/conversations/{conversation}").json()["messages"]
        self.assertEqual([m["content"] for m in messages], ["Hejka", "Trzecia"])

    def test_rating_summary_and_export(self):
        conversation = self.client.post("/api/conversations").json()["id"]
        good = self.send(conversation, "Hej")["assistant_message"]["id"]
        bad = self.send(conversation, "Ile to 2+2?")["assistant_message"]["id"]
        rated = self.client.put(f"/api/messages/{good}/rating", json={"rating": 1})
        self.assertEqual(rated.json()["rating"], 1)
        self.client.put(f"/api/messages/{bad}/rating", json={"rating": -1, "correction": "4"})
        self.assertEqual(self.client.put("/api/messages/1/rating", json={"rating": 1}).status_code, 404)
        self.assertEqual(
            self.client.get("/api/ratings").json(),
            {"good": 1, "bad": 1, "corrected": 1, "exportable": 2},
        )
        exported = self.client.get("/api/export/sft.jsonl")
        self.assertIn("attachment", exported.headers["content-disposition"])
        rows = [json.loads(line) for line in exported.text.splitlines()]
        self.assertEqual(rows[1], {
            "prompt": "Ile to 2+2?", "answer": "4", "history": [["Hej", "Pierwsza", False]],
        })


if __name__ == "__main__":
    unittest.main()
