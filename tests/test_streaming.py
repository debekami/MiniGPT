"""Streaming answers. Fake or random models, no training."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from fastapi.testclient import TestClient

from minigpt.api.app import create_app
from minigpt.api.settings import AppSettings
from minigpt.conversation import extract_assistant_response, visible_partial_answer
from minigpt.generation.generator import generate
from minigpt.runtime import GenerationConfig

STREAM = {"Accept": "application/x-ndjson"}


class FakeRuntime:
    info = {
        "checkpoint_path": "x", "device": "cpu", "parameter_count": 1,
        "context_length": 512, "vocab_size": 3, "tokenizer_type": "char",
    }

    def __init__(self, pieces, failure=None):
        self.pieces = pieces
        self.failure = failure
        self.tokenizer = mock.Mock(encode=list)
        self.generation = GenerationConfig()
        self.wait = None

    def generate_text(self, prompt, generation=None, on_text=None):
        text = ""
        for piece in self.pieces:
            text += piece
            if on_text is not None and on_text(text) is True:
                break
            if self.wait is not None and not self.wait.wait(5):
                raise TimeoutError
        if self.failure is not None:
            raise self.failure
        return prompt + text


class VisibleTextTests(unittest.TestCase):
    def test_shown_text_only_grows_and_ends_as_the_final_answer(self):
        texts = (
            " Cześć! Jak mogę pomóc?",
            " Tak.\n<|user|>: coś jeszcze",
            " Linia\ndruga <|us linia\nTy wiesz",
            "\n\n odpowiedź \n\n",
        )
        for text in texts:
            shown = ""
            for end in range(len(text) + 1):
                visible = visible_partial_answer(text[:end])
                self.assertTrue(visible.startswith(shown), (text, visible, shown))
                shown = visible
            self.assertTrue(
                extract_assistant_response("P" + text, "P").startswith(shown)
            )

    def test_incomplete_character_and_marker_wait(self):
        self.assertEqual(visible_partial_answer(" Za�"), "Za")
        self.assertEqual(visible_partial_answer(" Tak\n<|us"), "Tak")
        self.assertEqual(visible_partial_answer(" Tak\n<|user|>: x"), "Tak")


class StreamingApiTests(unittest.TestCase):
    def open(self, runtime):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        settings = AppSettings(
            checkpoint="x", database_path=Path(temporary.name) / "db.sqlite3"
        )
        patcher = mock.patch(
            "minigpt.api.app.InferenceRuntime.from_checkpoint", return_value=runtime
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        client = TestClient(create_app(settings))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.path = f"/api/conversations/{client.post('/api/conversations').json()['id']}"
        return client

    def lines(self, response):
        return [json.loads(line) for line in response.text.splitlines()]

    def test_deltas_then_the_saved_messages(self):
        client = self.open(FakeRuntime([" Sto", "licą", " Polski", "\n<|us", "er|>: x"]))
        response = client.post(self.path + "/chat", json={"message": "P?"}, headers=STREAM)
        self.assertEqual(response.headers["content-type"], "application/x-ndjson")
        *deltas, done = self.lines(response)
        self.assertEqual([d["text"] for d in deltas], ["Sto", "licą", " Polski"])
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["assistant_message"]["content"], "Stolicą Polski")
        saved = client.get(self.path).json()["messages"]
        self.assertEqual([m["content"] for m in saved], ["P?", "Stolicą Polski"])

        plain = client.post(self.path + "/chat", json={"message": "P?"}).json()
        self.assertEqual(plain["assistant_message"]["content"], "Stolicą Polski")

    def test_token_usage_adds_up_and_survives_deletion(self):
        client = self.open(FakeRuntime([" abc"]))
        empty = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        self.assertEqual(
            client.get("/api/usage").json(), {"total": empty, "conversations": {}}
        )
        # The fake tokenizer makes one token of every character.
        prompt = "<|user|>: P\n<|assistant|>:"
        second = prompt + " abc\n" + prompt
        client.post(self.path + "/chat", json={"message": "P"}, headers=STREAM)
        client.post(self.path + "/chat", json={"message": "P"})
        expected = {
            "input_tokens": len(prompt) + len(second),
            "output_tokens": 8,
            "total_tokens": len(prompt) + len(second) + 8,
        }
        identifier = self.path.rsplit("/", 1)[1]
        usage = client.get("/api/usage").json()
        self.assertEqual(usage, {"total": expected, "conversations": {identifier: expected}})
        client.delete(self.path)
        self.assertEqual(
            client.get("/api/usage").json(), {"total": expected, "conversations": {}}
        )

    def test_failed_turn_costs_nothing(self):
        client = self.open(FakeRuntime([" a"], failure=ValueError("x")))
        client.post(self.path + "/chat", json={"message": "P"})
        self.assertEqual(client.get("/api/usage").json()["total"]["total_tokens"], 0)

    def test_text_is_sent_before_the_answer_is_finished(self):
        runtime = FakeRuntime([" a", " b"])
        client = self.open(runtime)
        runtime.wait = threading.Event()
        self.addCleanup(runtime.wait.set)
        seen = threading.Event()
        from minigpt.api import app as app_module

        original = app_module.visible_partial_answer

        def spy(text):
            seen.set()
            return original(text)

        with mock.patch.object(app_module, "visible_partial_answer", spy):
            # The fake model is stuck after its first piece until it is released.
            threading.Timer(0.3, runtime.wait.set).start()
            response = client.post(
                self.path + "/chat", json={"message": "P"}, headers=STREAM
            )
        self.assertTrue(seen.is_set())
        self.assertEqual([e["type"] for e in self.lines(response)],
                         ["delta", "delta", "done"])

    def stop_after_first_piece(self, pieces):
        runtime = FakeRuntime(pieces)
        client = self.open(runtime)
        generate = runtime.generate_text

        def stopping(prompt, generation=None, on_text=None):
            def stop_then_report(text):
                # As if the user clicked while the model was writing.
                self.assertEqual(client.post(self.path + "/stop").status_code, 204)
                return on_text(text)

            return generate(prompt, generation, stop_then_report)

        runtime.generate_text = stopping
        return client, client.post(self.path + "/chat", json={"message": "P"}, headers=STREAM)

    def test_stopping_saves_what_was_written(self):
        client, response = self.stop_after_first_piece([" Pierwsze\ufffd", " drugie"])
        self.assertEqual([e["type"] for e in self.lines(response)], ["delta", "done"])
        saved = client.get(self.path).json()["messages"]
        self.assertEqual([m["content"] for m in saved], ["P", "Pierwsze"])
        self.assertGreater(client.get("/api/usage").json()["total"]["total_tokens"], 0)

    def test_stopping_before_any_text_saves_nothing(self):
        client, response = self.stop_after_first_piece([" ", " drugie"])
        self.assertEqual(response.status_code, 499)
        self.assertEqual(client.get(self.path).json()["messages"], [])

    def test_stopping_nothing_is_harmless(self):
        client = self.open(FakeRuntime([" a", " b"]))
        self.assertEqual(client.post(self.path + "/stop").status_code, 204)
        response = client.post(self.path + "/chat", json={"message": "P"}, headers=STREAM)
        self.assertEqual(self.lines(response)[-1]["assistant_message"]["content"], "a b")

    def test_generator_stops_when_told(self):
        tokenizer = mock.Mock(
            spec=["encode", "decode", "vocab_size"], encode=lambda text: [0],
            decode=lambda tokens: "x" * len(tokens), vocab_size=3,
        )

        class Model:
            context_length = 8

            def set_training(self, mode):
                pass

            def __call__(self, inputs):
                return mock.Mock(data=np.zeros((1, inputs.shape[1], 3)))

        text = generate(Model(), tokenizer, "x", max_new_tokens=6,
                        on_text=lambda answer: len(answer) == 2)
        self.assertEqual(text, "xxx")

    def test_early_errors_are_http_errors_and_late_ones_end_the_stream(self):
        client = self.open(FakeRuntime([], failure=ValueError("x")))
        self.assertEqual(
            client.post("/api/conversations/none/chat", json={"message": "P"},
                        headers=STREAM).status_code, 404)
        self.assertEqual(
            client.post(self.path + "/chat", json={"message": "P"},
                        headers=STREAM).status_code, 500)

        client = self.open(FakeRuntime([" a"], failure=ValueError("x")))
        response = client.post(self.path + "/chat", json={"message": "P"}, headers=STREAM)
        self.assertEqual([e["type"] for e in self.lines(response)], ["delta", "error"])
        self.assertEqual(self.lines(response)[-1]["status"], 500)
        self.assertEqual(client.get(self.path).json()["messages"], [])


if __name__ == "__main__":
    unittest.main()
