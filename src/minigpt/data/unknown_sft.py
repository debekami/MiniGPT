"""Questions the model cannot know the answer to, answered with "nie wiem".

A small model asked about someone it never read about makes something up.
These rows show it the other answer: about invented people, places and
companies (new names every time, so it cannot learn the names themselves),
about facts too detailed to be in any text, and about the user's own life.

The templates are in ``sft_data/niewiem/pytania.txt``. The invented names are
checked against the people and places of ``sft_data/wiedza/``, which the
model does learn, so it does not get two answers for one question.
"""
import random
import re
from datetime import date, timedelta

from minigpt.data.chat_sft import key, vary_prompt
from minigpt.data.intents_sft import load_intents
from minigpt.data.sft_files import read_table, sft_data_dir

_FIRST_MALE = ("Marek", "Tomasz", "Paweł", "Krzysztof", "Andrzej", "Jakub", "Łukasz",
               "Michał", "Grzegorz", "Wojciech", "Kamil", "Damian", "Rafał", "Jerzy")
_FIRST_FEMALE = ("Anna", "Katarzyna", "Magdalena", "Agnieszka", "Joanna", "Monika",
                 "Ewa", "Barbara", "Natalia", "Zofia", "Aleksandra", "Karolina")
_ONSETS = ("Br", "Kr", "Gw", "Ch", "Sz", "Pł", "Dr", "Wr", "St", "Zb", "M", "L",
           "P", "T", "R", "K", "G", "W", "N", "B", "Cz", "Gr", "Tr", "Fr")
_VOWELS = ("a", "e", "o", "u", "y", "i", "ę", "ó")
_MIDDLES = ("r", "l", "n", "w", "ch", "sz", "cz", "d", "t", "k", "m", "rz", "st", "b")
_MALE_ENDINGS = ("owski", "ewski", "iak", "ecki", "owicz", "ała", "yk", "uch", "oń")
_FEMALE_ENDINGS = ("owska", "ewska", "iak", "ecka", "owicz", "ała", "yk", "uch", "oń")
_PLACE_ENDINGS = ("owo", "ice", "ów", "no", "ki", "in", "ewo", "any", "ówka")
_COMPANY_ENDINGS = ("ex", "pol", "tech", "bud", "med", "trans", "soft", "mar")
_CITIES_LOCATIVE = ("w Warszawie", "w Krakowie", "w Gdańsku", "w Poznaniu",
                    "we Wrocławiu", "w Łodzi", "w Lublinie", "w Szczecinie")
_MONTHS = ("stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca",
           "sierpnia", "września", "października", "listopada", "grudnia")
_PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


def _stem(rng):
    return rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_MIDDLES)


class NameMaker:
    """Invented names that are not among the people and places taught."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        known = read_table("wiedza/ludzie.txt") + read_table("wiedza/miejsca.txt")
        self.known = {word.casefold() for word in re.findall(r"\w+", known)}

    def _fresh(self, make):
        for _ in range(100):
            name = make()
            if not any(word.casefold() in self.known for word in name.split()):
                return name
        raise RuntimeError("Nie udało się wymyślić nowej nazwy")

    def person(self):
        rng = self.rng
        if rng.random() < 0.5:
            return self._fresh(lambda: f"{rng.choice(_FIRST_MALE)} "
                                       f"{_stem(rng)}{rng.choice(_MALE_ENDINGS)}")
        return self._fresh(lambda: f"{rng.choice(_FIRST_FEMALE)} "
                                   f"{_stem(rng)}{rng.choice(_FEMALE_ENDINGS)}")

    def place(self):
        return self._fresh(lambda: _stem(self.rng) + self.rng.choice(_PLACE_ENDINGS))

    def company(self):
        return self._fresh(lambda: _stem(self.rng) + self.rng.choice(_COMPANY_ENDINGS))

    def value(self, name: str) -> str:
        rng = self.rng
        if name == "osoba":
            return self.person()
        if name == "miejscowość":
            return self.place()
        if name == "firma":
            return self.company()
        if name == "w_mieście":
            return rng.choice(_CITIES_LOCATIVE)
        if name == "data":
            day = date(1950, 1, 1) + timedelta(days=rng.randrange(365 * 70))
            return f"{day.day} {_MONTHS[day.month - 1]} {day.year}"
        raise ValueError(f"Nieznane pole w pytaniu: {{{name}}}")


def fill(template: str, values: dict) -> str:
    return _PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def unknown_rows(
    examples: int = 600,
    personal_repeats: int = 2,
    validation_share: float = 0.15,
    excluded=(),
    seed: int = 47,
    directory=None,
) -> tuple[list[dict], list[dict]]:
    """Return (training rows, validation rows).

    Blocks with invented names share ``examples`` rows; each question about
    the user's life is used ``personal_repeats`` times. A share of the
    question templates of every block is held out for validation, so it
    shows whether the model answers "nie wiem" to new wordings, too.
    """
    directory = sft_data_dir() / "niewiem" if directory is None else directory
    rng = random.Random(seed)
    names = NameMaker(rng)
    taken = {key(prompt) for prompt in excluded}
    blocks = load_intents(directory)
    generated = [b for b in blocks if any(_PLACEHOLDER.search(p) for p in b["prompts"])]
    per_block = examples // max(1, len(generated))
    training, validation = [], []
    for block in blocks:
        templates = list(enumerate(block["prompts"]))
        rng.shuffle(templates)
        held = max(1, round(len(templates) * validation_share)) if len(templates) >= 5 else 0
        held_out, kept = templates[:held], templates[held:]
        is_generated = block in generated

        def row(template_index, template, block=block):
            values = {
                name: names.value(name)
                for name in dict.fromkeys(_PLACEHOLDER.findall(template))
            }
            answer = block["answers"][template_index % len(block["answers"])]
            return {"prompt": fill(template, values), "answer": fill(answer, values)}

        for index, template in held_out:
            for _ in range(3 if is_generated else 1):
                validation.append(row(index, template))
        if is_generated:
            for _ in range(per_block):
                index, template = rng.choice(kept)
                training.append(row(index, template))
        else:
            for index, template in kept:
                if key(template) in taken:
                    continue
                for repeat in range(personal_repeats):
                    sample = row(index, template)
                    if repeat:
                        sample["prompt"] = vary_prompt(sample["prompt"], rng)
                    training.append(sample)
    return training, validation


def unknown_prompts(directory=None) -> list[str]:
    """Questions without invented names; no other data may answer them."""
    directory = sft_data_dir() / "niewiem" if directory is None else directory
    return [
        prompt for block in load_intents(directory) for prompt in block["prompts"]
        if not _PLACEHOLDER.search(prompt)
    ]
