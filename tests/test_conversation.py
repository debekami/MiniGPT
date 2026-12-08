import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt import cli
from minigpt.conversation import extract_assistant_response, format_history


class ConversationTests(unittest.TestCase):
    def test_format_history_matches_existing_prompt_template(self):
        history = [["cześć", "Witaj"], ["Jak się masz?", None]]
        self.assertEqual(
            format_history(history),
            "<|user|>: cześć\n<|assistant|>: Witaj\n"
            "<|user|>: Jak się masz?\n<|assistant|>:",
        )

    def test_response_extraction_matches_cli_prefix_and_marker_rules(self):
        prompt = "<|user|>: pytanie\n<|assistant|>:"
        generated = prompt + " odpowiedź\n<|user|>: kolejna tura"
        self.assertEqual(extract_assistant_response(generated, prompt), "odpowiedź")

    def test_cli_reexports_and_uses_shared_conversation_helpers(self):
        self.assertIs(cli.format_history, format_history)
        self.assertIs(cli.extract_assistant_response, extract_assistant_response)


if __name__ == "__main__":
    unittest.main()
