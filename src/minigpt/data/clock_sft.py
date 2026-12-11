"""Questions about the date and time, answered with clock calls.

The questions are in ``sft_data/zegar/pytania.txt`` (blocks like in
sft_data/sytuacje/). An answer such as "Jest {godzina}." becomes
"<<godzina=14:36>>Jest 14:36." with a random moment, a different one in every
repetition, so the model learns to copy whatever the clock says instead of
remembering one time. The clock output itself is not a training target
(see minigpt.tools.calculator.split_tool_output).
"""
import random
import re
from datetime import datetime, timedelta

from minigpt.data.chat_sft import key, vary_prompt
from minigpt.data.intents_sft import load_intents
from minigpt.data.sft_files import sft_data_dir
from minigpt.tools.calculator import CALL_END, CALL_START
from minigpt.tools.clock import CLOCK_CALLS, clock_value

_PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


def random_moment(rng: random.Random) -> datetime:
    start = datetime(2020, 1, 1)  # noqa: DTZ001 - wall-clock time, like the tool
    return start + timedelta(minutes=rng.randrange(60 * 24 * 365 * 15))


def clock_answer(template: str, now: datetime) -> str:
    """"Jest {godzina}." -> "<<godzina=14:36>>Jest 14:36."."""
    names = _PLACEHOLDER.findall(template)
    unknown = [name for name in names if name not in CLOCK_CALLS]
    if unknown:
        raise ValueError(f"Nieznane wywołanie zegara: {unknown}")
    values = {name: clock_value(name, now) for name in names}
    calls = "".join(
        f"{CALL_START}{name}={values[name]}{CALL_END}" for name in dict.fromkeys(names)
    )
    return calls + _PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def clock_rows(
    excluded=(),
    repeats: int = 6,
    validation_share: float = 0.15,
    seed: int = 45,
    directory=None,
) -> tuple[list[dict], list[dict]]:
    """Return (training rows, validation rows).

    Every training question appears ``repeats`` times, each time with another
    moment (and from the second time on typed the way people type). A share
    of the questions of each block is held out for validation.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    directory = sft_data_dir() / "zegar" if directory is None else directory
    taken = {key(prompt) for prompt in excluded}
    rng = random.Random(seed)
    training, validation = [], []
    for block in load_intents(directory):
        pairs = []
        for index, prompt in enumerate(block["prompts"]):
            if key(prompt) in taken:
                continue
            taken.add(key(prompt))
            pairs.append((prompt, block["answers"][index % len(block["answers"])]))
        held = max(1, round(len(pairs) * validation_share)) if len(pairs) >= 5 else 0
        order = list(range(len(pairs)))
        rng.shuffle(order)
        held_out = set(order[:held])
        for index, (prompt, template) in enumerate(pairs):
            if index in held_out:
                validation.append({
                    "prompt": prompt,
                    "answer": clock_answer(template, random_moment(rng)),
                })
                continue
            for repeat in range(repeats):
                training.append({
                    "prompt": prompt if repeat == 0 else vary_prompt(prompt, rng),
                    "answer": clock_answer(template, random_moment(rng)),
                })
    return training, validation


def clock_prompts(directory=None) -> list[str]:
    """Every question of the files; other data must not answer them."""
    directory = sft_data_dir() / "zegar" if directory is None else directory
    return [prompt for block in load_intents(directory) for prompt in block["prompts"]]
