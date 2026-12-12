import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.cli import format_history
from minigpt.runtime import GenerationConfig


class CharacterCountTokenizer:
    vocab_size = 512

    def encode(self, text):
        return list(range(len(text)))


class CliRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.checkpoint_path = Path(__file__).resolve().parent / "_cli_runtime_checkpoint"
        self.checkpoint_path.mkdir()
        for filename in ("config.json", "tokenizer.json", "weights.npz"):
            (self.checkpoint_path / filename).touch()

    def tearDown(self):
        for child in self.checkpoint_path.iterdir():
            child.unlink()
        self.checkpoint_path.rmdir()

    def make_runtime(self, context_length=256, answers=None):
        answers = iter(answers or [])
        return SimpleNamespace(
            info={
                "parameter_count": 123,
                "context_length": context_length,
                "vocab_size": 512,
            },
            tokenizer=CharacterCountTokenizer(),
            generate_text=mock.Mock(
                side_effect=lambda prompt: prompt + next(answers)
            ),
        )

    def run_cli(self, inputs, args, runtime):
        import minigpt.runtime as runtime_package
        import minigpt.cli as cli

        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["minigpt", *args]),
            mock.patch("builtins.input", side_effect=inputs),
            mock.patch.object(
                runtime_package.InferenceRuntime,
                "from_checkpoint",
                return_value=runtime,
            ) as from_checkpoint,
            contextlib.redirect_stdout(output),
        ):
            cli.main()
        return output.getvalue(), from_checkpoint

    def test_cli_builds_one_runtime_and_preserves_history_and_generation_config(self):
        runtime = self.make_runtime(answers=[" answer one\n", " answer two\n"])
        output, from_checkpoint = self.run_cli(
            ["hello", "again", "/exit"],
            [
                "--checkpoint", str(self.checkpoint_path),
                "--device", "cpu",
                "--max-new-tokens", "12",
                "--temperature", "0.7",
                "--top-k", "5",
            ],
            runtime,
        )

        from_checkpoint.assert_called_once_with(
            self.checkpoint_path,
            device="cpu",
            generation=GenerationConfig(
                max_new_tokens=12,
                temperature=0.7,
                top_k=5,
            ),
            effort_samples={"low": 1, "medium": 4, "high": 16},
        )
        self.assertEqual(runtime.generate_text.call_count, 2)
        self.assertEqual(
            runtime.generate_text.call_args_list[0].args[0],
            format_history([["hello", None]]),
        )
        self.assertEqual(
            runtime.generate_text.call_args_list[1].args[0],
            format_history([["hello", "answer one"], ["again", None]]),
        )
        self.assertIn("Asystent > answer one", output)
        self.assertIn("Asystent > answer two", output)

    def test_cli_truncates_old_turns_to_context_before_generating(self):
        runtime = self.make_runtime(context_length=55, answers=[" first\n", " second\n"])
        self.run_cli(
            ["one", "two", "/exit"],
            ["--checkpoint", str(self.checkpoint_path)],
            runtime,
        )

        first_prompt = runtime.generate_text.call_args_list[0].args[0]
        second_prompt = runtime.generate_text.call_args_list[1].args[0]
        self.assertIn("one", first_prompt)
        self.assertIn("two", second_prompt)
        self.assertNotIn("one", second_prompt)
        self.assertLessEqual(len(second_prompt), runtime.info["context_length"])

    def test_cli_reports_runtime_checkpoint_errors_cleanly(self):
        import minigpt.runtime as runtime_package
        import minigpt.cli as cli

        error = io.StringIO()
        with (
            mock.patch.object(
                sys,
                "argv",
                ["minigpt", "--checkpoint", str(self.checkpoint_path)],
            ),
            mock.patch.object(
                runtime_package.InferenceRuntime,
                "from_checkpoint",
                side_effect=ValueError("invalid checkpoint contents"),
            ),
            contextlib.redirect_stderr(error),
            self.assertRaises(SystemExit) as raised,
        ):
            cli.main()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Nie udało się wczytać checkpointu", error.getvalue())
        self.assertIn("invalid checkpoint contents", error.getvalue())

    def test_cli_passes_explicit_gpu_selection_to_runtime(self):
        runtime = self.make_runtime(answers=[])
        _, from_checkpoint = self.run_cli(
            ["/exit"],
            ["--checkpoint", str(self.checkpoint_path), "--device", "gpu"],
            runtime,
        )

        self.assertEqual(from_checkpoint.call_args.kwargs["device"], "gpu")
        self.assertEqual(runtime.generate_text.call_count, 0)

    def test_cli_passes_cpu_and_default_generation_config_when_options_are_omitted(self):
        runtime = self.make_runtime(answers=[])
        _, from_checkpoint = self.run_cli(
            ["/exit"],
            ["--checkpoint", str(self.checkpoint_path)],
            runtime,
        )

        from_checkpoint.assert_called_once_with(
            self.checkpoint_path,
            device="cpu",
            generation=GenerationConfig(),
            effort_samples={"low": 1, "medium": 4, "high": 16},
        )


if __name__ == "__main__":
    unittest.main()
