import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from minigpt.conversation import extract_assistant_response, visible_partial_answer
from minigpt.data.instruction_dataset import InstructionDataset
from minigpt.generation.generator import generate
from minigpt.tools.calculator import (
    annotate,
    calculate,
    calculator_for,
    complete_call,
    split_tool_output,
    strip_calls,
)


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        for expression, result in (
            ("298 + 55", "353"), ("5 - 8", "-3"), ("7 * 8", "56"), ("56 / 8", "7"),
            ("7 / 2", "3,5"), ("10 : 4", "2,5"), ("3 × 4", "12"), ("2 * (3 + 4)", "14"),
            ("3,5 + 1", "4,5"), ("1 / 3", "0,333333"), ("-4 + 1", "-3"),
        ):
            self.assertEqual(calculate(expression), result, expression)

    def test_refuses_anything_else(self):
        for expression in (
            "10 / 0", "__import__('os')", "2 ** 100", "1e999", "abc", "", "()",
            "9" * 20 + " * 9", "1 +" * 40 + "1",
        ):
            self.assertIsNone(calculate(expression), expression)

    def test_complete_call_only_for_an_open_call(self):
        self.assertEqual(complete_call("<<12 + 7="), "19>>")
        self.assertEqual(complete_call("Hmm. <<10 / 0="), "?>>")
        self.assertIsNone(complete_call("12 + 7 ="))
        self.assertIsNone(complete_call("<<12 + 7=19>>12 + 7 ="))

    def test_numbers_must_come_from_the_conversation(self):
        tool = calculator_for("<|user|>: napisz mi 10 zdań\n<|assistant|>:")
        self.assertEqual(tool("<<1 - 10="), "?>>")
        tool = calculator_for("<|user|>: Ile to 12 + 7?\n<|assistant|>:")
        self.assertEqual(tool("<<12 + 7="), "19>>")
        self.assertEqual(tool("<<12 + 8="), "?>>")
        # An earlier result may be used, and decimal commas match dots.
        self.assertEqual(tool("<<12 + 7=19>>12 + 7 = 19. <<19 - 7="), "12>>")
        self.assertEqual(calculator_for("Ile to 1,5 + 2?")("<<1.5 + 2="), "3,5>>")
        # The clock needs no numbers; without a prompt nothing is checked.
        self.assertNotEqual(calculator_for("Która godzina?")("<<godzina="), "?>>")
        self.assertEqual(complete_call("<<1 - 10="), "-9>>")

    def test_calls_are_hidden_from_the_user(self):
        self.assertEqual(strip_calls("<<12 + 7=19>>12 + 7 = 19."), "12 + 7 = 19.")
        self.assertEqual(strip_calls("Wynik: <<12 + 7", partial=True), "Wynik: ")
        self.assertEqual(strip_calls("Wynik: <", partial=True), "Wynik: ")
        prompt = "<|user|>: Ile to 12 + 7?\n<|assistant|>:"
        generated = prompt + " <<12 + 7=19>>12 + 7 = 19.\n<|user|>:"
        self.assertEqual(extract_assistant_response(generated, prompt), "12 + 7 = 19.")
        self.assertEqual(visible_partial_answer(" <<12 + 7=1"), "")
        self.assertEqual(visible_partial_answer(" <<12 + 7=19>>12 + 7"), "12 + 7")

    def test_annotate_adds_calls_before_correct_equations(self):
        self.assertEqual(
            annotate("12 + 7 = 19. Masz 19 jabłek."),
            "<<12 + 7=19>>12 + 7 = 19. Masz 19 jabłek.",
        )
        self.assertEqual(annotate("3 * 3 * 3 = 27."), "<<3 * 3 * 3=27>>3 * 3 * 3 = 27.")
        self.assertEqual(annotate("2 + 2 = 5."), "2 + 2 = 5.")  # wrong: untouched
        self.assertEqual(annotate("Stolicą jest Paryż."), "Stolicą jest Paryż.")
        once = annotate("6 * 8 = 48.")
        self.assertEqual(annotate(once), once)

    def test_split_marks_calculator_output(self):
        self.assertEqual(
            split_tool_output(" <<2 + 3=5>>2 + 3 = 5."),
            [(" <<2 + 3=", True), ("5>>", False), ("2 + 3 = 5.", True)],
        )
        self.assertEqual(split_tool_output(" Cześć!"), [(" Cześć!", True)])


class CharTokenizer:
    def __init__(self, alphabet):
        self.alphabet = alphabet
        self.vocab_size = len(alphabet)

    def encode(self, text):
        return [self.alphabet.index(char) for char in text]

    def decode(self, tokens):
        return "".join(self.alphabet[token] for token in tokens)


class ScriptedModel:
    """Writes a fixed answer, but gets every result digit wrong on purpose."""

    context_length = 64

    def __init__(self, tokenizer, prompt, script):
        self.tokenizer, self.prompt, self.script = tokenizer, prompt, script
        self.blocks = []

    def set_training(self, mode):
        pass

    def __call__(self, inputs):
        written = self.tokenizer.decode(list(inputs[0]))[len(self.prompt):]
        next_char = self.script[len(written)] if len(written) < len(self.script) else "\n"
        if written.endswith("=") and "<<" in written and ">>" not in written:
            next_char = "9"  # the model's own guess; the calculator overrides it
        logits = np.zeros((1, inputs.shape[1], self.tokenizer.vocab_size))
        logits[0, -1, self.tokenizer.alphabet.index(next_char)] = 1.0
        return SimpleNamespace(data=logits)


class GenerationWithCalculatorTests(unittest.TestCase):
    def test_calculator_writes_the_result_into_the_answer(self):
        tokenizer = CharTokenizer("0123456789+=<> .\nI?")
        prompt = "I?"
        model = ScriptedModel(tokenizer, prompt, "<<2+3=5>>5.")
        with_tool = generate(model, tokenizer, prompt, max_new_tokens=20,
                             tool=complete_call)
        self.assertTrue(with_tool.startswith("I?<<2+3=5>>5."), with_tool)
        without_tool = generate(model, tokenizer, prompt, max_new_tokens=20)
        self.assertTrue(without_tool.startswith("I?<<2+3=9"), without_tool)


class MaskTests(unittest.TestCase):
    def test_calculator_output_is_not_a_training_target(self):
        tokenizer = CharTokenizer("0123456789+=<> .\n|:usertainI?")
        tokenizer.eos_id = None
        dataset = InstructionDataset(
            [{"prompt": "I?", "answer": "<<2+3=5>>5."}], tokenizer, context_length=64
        )
        _, targets, mask = dataset[0]
        trained = tokenizer.decode([int(t) for t, m in zip(targets, mask) if m])
        self.assertEqual(trained, " <<2+3=5.\n")


if __name__ == "__main__":
    unittest.main()
