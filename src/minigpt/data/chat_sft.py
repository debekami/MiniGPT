"""Everyday messages and their spelling variants for fine-tuning.

People write "czesc" and "siema" without capitals, accents or full stops, and
they answer the assistant instead of starting over. The messages are in
sft_data/rozmowy/; nothing there repeats the evaluation questions.
"""
import random
import re

from minigpt.data.sft_files import read_table
from minigpt.tokenizer.special import escape_special

_PLAIN = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def key(prompt: str) -> str:
    """The same for every spelling variant of one message."""
    plain = prompt.casefold().translate(_PLAIN)
    return re.sub(r"\W+", " ", plain).strip() or plain.strip()


def small_talk_rows() -> list[dict]:
    rows = []
    for group in read_table("rozmowy/krotkie.txt").strip().split("\n\n"):
        prompts, answers = (
            [part.strip() for part in line.split(" | ")] for line in group.splitlines()
        )
        # Every answer is used, but a message has one right answer: greedy
        # generation cannot choose between several.
        rows += [
            {"prompt": prompt, "answer": answers[i % len(answers)]}
            for i, prompt in enumerate(prompts)
        ]
    # The first group in which a message appears decides.
    return list({row["prompt"]: row for row in reversed(rows)}.values())[::-1]


def vary_prompt(prompt: str, rng: random.Random) -> str:
    """Write a message the way people type it on a phone."""
    if "'" not in prompt and '"' not in prompt:  # quoted words must stay exact
        if rng.random() < 0.6:
            prompt = prompt.lower()
        if rng.random() < 0.4:
            prompt = prompt.translate(_PLAIN)
    if rng.random() < 0.5:
        prompt = prompt.rstrip(" .!?") or prompt
    return prompt


def join_turns(turns, prompt: str) -> str:
    """One prompt with earlier turns, exactly as minigpt.conversation writes it."""
    history = "".join(
        f"{escape_special(user)}\n<|assistant|>: {escape_special(answer)}\n<|user|>: "
        for user, answer in turns
    )
    return history + escape_special(prompt)


def multi_turn_rows(rows, count: int, seed: int = 42) -> list[dict]:
    """Conversations in which the last message is the one to answer.

    ``rows`` must be training rows: they also serve as the history. Each
    result has the earlier turns in "history" as [user, answer, trained]
    (minigpt.data.dialogue): the earlier answers are trained too, except an
    answer replaced by a follow-up line, which does not answer its message.
    """
    rng = random.Random(seed)
    result = []
    follow_ups = [
        [part.strip() for part in line.split(" | ")]
        for line in read_table("rozmowy/odpowiedzi_na_odpowiedz.txt").strip().splitlines()
    ]
    for _ in range(count):
        turns = [
            [row["prompt"], row["answer"], True]
            for row in rng.sample(rows, rng.choice((1, 1, 2, 3)))
        ]
        if rng.random() < 0.15:
            said, prompt, answer = rng.choice(follow_ups)
            turns[-1] = [turns[-1][0], said, False]
        else:
            row = rng.choice(rows)
            prompt, answer = row["prompt"], row["answer"]
        result.append({"prompt": vary_prompt(prompt, rng), "answer": answer,
                       "history": turns})
    return result
