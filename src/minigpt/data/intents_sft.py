"""Everyday situations, each written in many ways, for fine-tuning.

A small model that sees every situation once only learns "this sentence ->
that answer". With a dozen phrasings of one situation it can learn what
the situation is, and answer a phrasing it has never seen.

The files in ``sft_data/sytuacje/`` hold blocks separated by a blank line:

    message | another way to say it | ...
    answer | another answer | ...

Every answer must fit every message of its block. Lines starting with "#"
are comments. A message gets one answer (greedy generation cannot choose
between several); the answers of a block are spread over its messages.
"""
import random
import re
from pathlib import Path

from minigpt.data.chat_sft import key, vary_prompt
from minigpt.data.sft_files import sft_data_dir

# Statements about the user's life; people often start them like this.
_STATEMENT_FILES = {"emocje", "wydarzenia", "codzienne", "zainteresowania"}
_OPENERS = ("Słuchaj, ", "Wiesz co? ", "Hej, ", "No więc ", "Powiem Ci, że ")


def load_intents(directory=None) -> list[dict]:
    """Return [{"source", "prompts", "answers"}] in file order."""
    directory = sft_data_dir() / "sytuacje" if directory is None else directory
    intents = []
    for path in sorted(Path(directory).glob("*.txt")):
        lines = [
            line.rstrip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ]
        for number, block in enumerate(re.split(r"\n\s*\n", "\n".join(lines).strip())):
            block_lines = [line for line in block.splitlines() if line.strip()]
            if len(block_lines) != 2:
                raise ValueError(
                    f"{path.name}, blok {number + 1}: potrzebne 2 linie "
                    f"(wiadomości i odpowiedzi), jest {len(block_lines)}"
                )
            prompts, answers = (
                [part.strip() for part in line.split(" | ") if part.strip()]
                for line in block_lines
            )
            intents.append({
                "source": path.stem,
                "prompts": prompts,
                "answers": answers,
            })
    return intents


def with_opener(prompt: str, rng: random.Random) -> str:
    opener = rng.choice(_OPENERS)
    # After "Wiesz co?" a new sentence starts; after the others it goes on.
    if not opener.endswith("? ") and prompt[:1].isupper() and prompt[1:2].islower():
        prompt = prompt[0].lower() + prompt[1:]
    return opener + prompt


def intent_rows(
    excluded=(),
    repeats: int = 3,
    validation_share: float = 0.1,
    seed: int = 42,
    directory=None,
) -> tuple[list[dict], list[dict]]:
    """Return (training rows, validation rows).

    A share of the messages of each situation is held out: the validation
    rows show whether the model answers phrasings it has not seen.
    Training holds every other message once as written and ``repeats - 1``
    times the way people type it on a phone. Messages whose key is in
    ``excluded`` (evaluation questions, prompts taught elsewhere) are skipped.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    taken = {key(prompt) for prompt in excluded}
    rng = random.Random(seed)
    training, validation = [], []
    for intent in load_intents(directory):
        pairs = []
        for index, prompt in enumerate(intent["prompts"]):
            prompt_key = key(prompt)
            if prompt_key in taken:
                continue
            taken.add(prompt_key)
            answer = intent["answers"][index % len(intent["answers"])]
            pairs.append({"prompt": prompt, "answer": answer})
        if not pairs:
            continue
        held = round(len(pairs) * validation_share) if len(pairs) >= 8 else 0
        order = list(range(len(pairs)))
        rng.shuffle(order)
        held_out = set(order[:held])
        statement = intent["source"] in _STATEMENT_FILES
        for index, row in enumerate(pairs):
            if index in held_out:
                validation.append(row)
                continue
            training.append(row)
            for _ in range(repeats - 1):
                prompt = row["prompt"]
                if statement and rng.random() < 0.3:
                    prompt = with_opener(prompt, rng)
                training.append({**row, "prompt": vary_prompt(prompt, rng)})
    return training, validation
