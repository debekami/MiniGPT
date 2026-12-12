import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from minigpt import evaluation
from minigpt.api import AppSettings, create_app
from minigpt.conversation import format_history
from minigpt.generation.best_of_n import (
    BEST_OF_N_TEMPERATURE,
    Candidate,
    numeric_result,
    parse_effort_samples,
    sampling_temperature,
    select,
)
from minigpt.generation.generator import SampleScore, generate
from minigpt.models.gpt import GPT
from minigpt.runtime import GenerationConfig, InferenceRuntime
from minigpt.runtime import inference as inference_module
from minigpt.tokenizer.bpe import BPETokenizer
from minigpt.tokenizer.special import ROLE_TOKENS

TEXT = "Ile to dwa plus trzy? 2+3=5. Wynik to pięć. Cześć, jak się masz? Dobrze. " * 30


def candidate(continuation, mean, tokens=4):
    return Candidate("P" + continuation, continuation, SampleScore(mean * tokens, tokens))


def make_tokenizer():
    tokenizer = BPETokenizer()
    tokenizer.fit_chunks([TEXT], 300)
    tokenizer.add_special_tokens(ROLE_TOKENS, 8)
    return tokenizer


def make_runtime(seed=0):
    np.random.seed(seed)
    tokenizer = make_tokenizer()
    model = GPT(tokenizer.vocab_size, 64, 16, 2, 1, positional="rope")
    return InferenceRuntime(
        model, tokenizer, "model", "cpu",
        generation=GenerationConfig(max_new_tokens=12, temperature=0.0),
    )


class SelectionTests(unittest.TestCase):
    def test_numeric_results_from_calculator_and_written_equations(self):
        self.assertEqual(numeric_result(" <<2 + 3=5>>2 + 3 = 5."), "5")
        self.assertEqual(numeric_result(" <<7 * 6=42>>To 42, a <<42 / 4=10.5>>"), "10.5")
        self.assertEqual(numeric_result(" Wynik: 12 + 7 = 19."), "19")
        self.assertEqual(numeric_result(" = 5.0"), numeric_result(" = 5"))
        self.assertEqual(numeric_result(" = 1 000"), "1000")
        self.assertIsNone(numeric_result(" <<kot=?>> Nie wiem."))  # refused
        self.assertIsNone(numeric_result(" Mam 3 koty."))  # a number, not a result

    def test_majority_vote_picks_the_most_common_result(self):
        chosen = select([
            candidate(" <<2+3=6>>6.", mean=-0.1),  # likeliest, but alone
            candidate(" <<2+3=5>>5.", mean=-0.9),
            candidate(" <<2+3=5>>Pięć.", mean=-0.5),
            candidate(" Nie wiem.", mean=-0.2),
        ])
        self.assertEqual(chosen.method, "majority")
        self.assertEqual(chosen.index, 2)  # the likelier of the two fives
        self.assertEqual(chosen.votes, {"6": 1, "5": 2})

    def test_a_tie_goes_to_the_likeliest_answer(self):
        chosen = select([
            candidate(" = 4", mean=-2.0),
            candidate(" = 5", mean=-0.3),
            candidate(" = 4", mean=-1.0),
            candidate(" = 5", mean=-0.6),
        ])
        self.assertEqual((chosen.method, chosen.index), ("majority", 1))

    def test_without_numbers_the_likeliest_answer_wins(self):
        chosen = select([
            candidate(" Hej!", mean=-1.2),
            candidate(" Cześć, co słychać?", mean=-0.4),
            Candidate("P", "", SampleScore()),  # empty: never the best
            candidate(" Siema.", mean=-0.8),
        ])
        self.assertEqual((chosen.method, chosen.index), ("likelihood", 1))

    def test_one_number_among_many_texts_does_not_vote(self):
        chosen = select([
            candidate(" = 7", mean=-3.0),
            candidate(" Hej!", mean=-0.5),
            candidate(" Cześć!", mean=-0.7),
            candidate(" Siema!", mean=-0.9),
        ])
        self.assertEqual((chosen.method, chosen.index), ("likelihood", 1))

    def test_effort_table_and_temperature(self):
        self.assertEqual(parse_effort_samples("1,4,16"), {"low": 1, "medium": 4, "high": 16})
        self.assertEqual(parse_effort_samples("1, 2, 8")["high"], 8)
        for bad in ("1,4", "0,4,16", "1,4,999", "a,b,c"):
            with self.assertRaises(ValueError):
                parse_effort_samples(bad)
        self.assertEqual(sampling_temperature(0.0, 4), BEST_OF_N_TEMPERATURE)
        self.assertEqual(sampling_temperature(0.3, 4), 0.3)
        self.assertEqual(sampling_temperature(0.0, 1), 0.0)
        with self.assertRaises(ValueError):
            GenerationConfig(effort="max")


class LogprobTests(unittest.TestCase):
    def test_generate_returns_the_log_likelihood_of_its_own_tokens(self):
        tokenizer = make_tokenizer()
        logits = np.log(np.full(tokenizer.vocab_size, 1e-6))
        word = tokenizer.encode(" pięć")[0]
        logits[word], logits[tokenizer.eos_id] = 0.0, -0.5

        class Model:
            context_length = 64
            blocks = ()

            def __init__(self):
                self.steps = 0

            def set_training(self, mode):
                pass

            def __call__(self, indices, cache=None):
                self.steps += 1
                step = logits.copy()
                if self.steps > 2:  # two words, then the end
                    step[tokenizer.eos_id] = 5.0
                return SimpleNamespace(data=np.tile(step, (1, indices.shape[1], 1)))

        text, score = generate(Model(), tokenizer, "<|user|>: hej\n<|assistant|>:", 5,
                               return_logprobs=True)
        log_softmax = logits - np.log(np.exp(logits).sum())
        end = logits.copy()
        end[tokenizer.eos_id] = 5.0
        end_logprob = (end - np.log(np.exp(end).sum()))[tokenizer.eos_id]
        self.assertEqual(score.token_count, 3)  # two words and EOS
        self.assertAlmostEqual(score.logprob_sum, 2 * log_softmax[word] + end_logprob, places=6)
        self.assertAlmostEqual(score.mean_logprob, score.logprob_sum / 3)
        self.assertTrue(text.endswith(tokenizer.decode([word, word])))

    def test_tool_tokens_do_not_count(self):
        tokenizer = make_tokenizer()
        equals = tokenizer.encode("=")[0]

        class Model:
            context_length = 64
            blocks = ()

            def set_training(self, mode):
                pass

            def __call__(self, indices, cache=None):
                step = np.zeros(tokenizer.vocab_size)
                written = tokenizer.decode(list(indices[0]))
                step[tokenizer.eos_id if "12345" in written else equals] = 9.0
                return SimpleNamespace(data=np.tile(step, (1, indices.shape[1], 1)))

        trace = []
        text, score = generate(
            Model(), tokenizer, "<|user|>: 2+3\n<|assistant|>:", 8,
            tool=lambda answer: "12345>>", trace=trace, return_logprobs=True,
        )
        self.assertIn("=12345>>", text)
        tool_tokens = sum(entry["p"] is None for entry in trace)
        self.assertGreater(tool_tokens, 0)
        self.assertEqual(score.token_count, 2)  # "=" and EOS; the tool's tokens not


class RuntimeTests(unittest.TestCase):
    def test_low_effort_is_exactly_the_previous_behaviour(self):
        runtime = make_runtime()
        prompt = format_history([["Cześć", None]])
        before = generate(
            runtime.model, runtime.tokenizer, prompt, max_new_tokens=12,
            temperature=0.0, top_k=10, repetition_penalty=1.3,
        )
        calls = []
        original = inference_module.generate

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return original(*args, **kwargs)

        selection = {}
        with mock.patch.object(inference_module, "generate", spy):
            after = runtime.generate_text(prompt, selection=selection)
        self.assertEqual(after, before)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("return_logprobs", calls[0])
        self.assertEqual(calls[0]["temperature"], 0.0)
        self.assertEqual((selection["samples"], selection["method"]), (1, "single"))

    def test_more_effort_draws_n_samples_above_zero_temperature(self):
        runtime = make_runtime()
        runtime.effort_samples = {"low": 1, "medium": 3, "high": 5}
        calls = []
        original = inference_module.generate

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return original(*args, **kwargs)

        prompt = format_history([["Ile to 2 + 3?", None]])
        selection = {}
        with mock.patch.object(inference_module, "generate", spy):
            text = runtime.generate_text(
                prompt,
                generation=GenerationConfig(max_new_tokens=8, temperature=0.0, effort="high"),
                selection=selection,
            )
        self.assertEqual(len(calls), 5)
        self.assertEqual({call["temperature"] for call in calls}, {BEST_OF_N_TEMPERATURE})
        self.assertTrue(all(call["return_logprobs"] for call in calls))
        self.assertTrue(all("tool" in call for call in calls))  # calculator per sample
        self.assertTrue(text.startswith(prompt))
        self.assertEqual(selection["samples"], 5)
        self.assertIn(selection["method"], ("majority", "likelihood"))
        self.assertEqual(selection["effort"], "high")

    def test_streaming_shows_only_the_chosen_answer_and_can_stop(self):
        runtime = make_runtime()
        prompt = format_history([["Cześć", None]])
        seen, trace = [], []
        text = runtime.generate_text(
            prompt, generation=GenerationConfig(max_new_tokens=6, effort="medium"),
            on_text=seen.append, trace=trace,
        )
        shown = [part for part in seen if part]
        self.assertEqual(shown, [text[len(prompt):]])
        # The trace is the chosen answer's, token for token.
        self.assertEqual(
            runtime.tokenizer.decode([entry["id"] for entry in trace]), text[len(prompt):]
        )

        drawn = []
        original = inference_module.generate

        def spy(*args, **kwargs):
            drawn.append(1)
            return original(*args, **kwargs)

        with mock.patch.object(inference_module, "generate", spy):
            runtime.generate_text(
                prompt, generation=GenerationConfig(max_new_tokens=6, effort="high"),
                on_text=lambda part: True,  # stop at once
            )
        self.assertEqual(len(drawn), 1)


class ApiTests(unittest.TestCase):
    def test_effort_reaches_the_runtime_and_is_validated(self):
        class Runtime:
            def __init__(self):
                self.info = {"checkpoint_path": "x", "device": "cpu", "parameter_count": 1,
                             "context_length": 512, "vocab_size": 3, "tokenizer_type": "char"}
                self.generation = GenerationConfig(6, 0.0, 3)
                self.tokenizer = SimpleNamespace(encode=lambda text: list(text))
                self.calls = []

            def generate_text(self, prompt, generation=None):
                self.calls.append(generation)
                return prompt + " odpowiedź"

        runtime = Runtime()
        with tempfile.TemporaryDirectory() as path:
            app = create_app(AppSettings(database_path=Path(path) / "db.sqlite3",
                                         effort_samples={"medium": 3}))
            with mock.patch("minigpt.api.app.InferenceRuntime.from_checkpoint",
                            return_value=runtime) as load, TestClient(app) as client:
                message = [{"role": "user", "content": "Cześć"}]
                ok = client.post("/api/chat", json={
                    "messages": message, "generation": {"effort": "high"},
                })
                default = client.post("/api/chat", json={"messages": message})
                self.assertEqual(default.status_code, 200)
                bad = client.post("/api/chat", json={
                    "messages": message, "generation": {"effort": "max"},
                })
                info = client.get("/api/models/minigpt").json()["generation_defaults"]
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(bad.status_code, 422)
        self.assertEqual([call.effort if call else "low" for call in runtime.calls],
                         ["high", "low"])
        self.assertEqual(load.call_args.kwargs["effort_samples"],
                         {"low": 1, "medium": 3, "high": 16})
        self.assertEqual(info["effort"], "low")
        self.assertEqual(info["effort_samples"], {"low": 1, "medium": 3, "high": 16})

    def test_environment_sets_the_default_effort_and_samples(self):
        with mock.patch.dict("os.environ", {
            "MINIGPT_EFFORT": "medium", "MINIGPT_EFFORT_SAMPLES": "1,2,6",
        }):
            settings = AppSettings.from_env()
        self.assertEqual(settings.generation.effort, "medium")
        self.assertEqual(settings.effort_samples, {"low": 1, "medium": 2, "high": 6})
        with mock.patch.dict("os.environ", {"MINIGPT_EFFORT_SAMPLES": "4,4"}), \
                self.assertRaises(ValueError):
            AppSettings.from_env()


class EvaluationTests(unittest.TestCase):
    def test_each_effort_level_is_scored_and_saved_apart(self):
        runtime = make_runtime()
        questions = [{"category": "matematyka", "prompt": "Ile to 2 + 3?", "number": 5},
                     {"category": "rozmowa", "prompt": "Cześć", "expect": ["cześć"]}]
        with tempfile.TemporaryDirectory() as reports, \
                mock.patch.object(InferenceRuntime, "from_checkpoint", return_value=runtime), \
                mock.patch.object(evaluation, "load_questions", return_value=questions), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            evaluation.main([
                "--checkpoint", "checkpoints/MiniGPTv3_SFT", "--reports", reports,
                "--effort", "low", "medium", "--effort-samples", "1,2,3",
                "--max-new-tokens", "6",
            ])
            history = (Path(reports) / "history.csv").read_text(encoding="utf-8")
            names = sorted(path.name.split("-")[0] for path in Path(reports).glob("*.txt"))
        models = {line.split(",")[1] for line in history.strip().splitlines()[1:]}
        self.assertEqual(models, {"MiniGPTv3_SFT", "MiniGPTv3_SFT@medium"})
        self.assertEqual(names, ["MiniGPTv3_SFT", "MiniGPTv3_SFT@medium"])
        self.assertIn("Porównanie poziomów", output.getvalue())
        self.assertIn("effort medium, 2 prób", output.getvalue())

    def test_the_same_level_scores_the_same_every_time(self):
        questions = [{"category": "rozmowa", "prompt": "Cześć", "expect": ["cześć"]}]
        answers = []
        for _ in range(2):
            runtime = make_runtime()
            runtime.effort_samples = {"low": 1, "medium": 4, "high": 4}
            args = SimpleNamespace(max_new_tokens=6, seed=7, reports=tempfile.mkdtemp())
            seen = []
            original = runtime.generate_text

            def recording(*a, _original=original, _seen=seen, **k):
                text = _original(*a, **k)
                _seen.append(text)
                return text

            runtime.generate_text = recording
            with contextlib.redirect_stdout(io.StringIO()):
                evaluation.run_level(runtime, questions, "m", "high", 4, args)
            answers.append(seen)
        self.assertEqual(answers[0], answers[1])


if __name__ == "__main__":
    unittest.main()
