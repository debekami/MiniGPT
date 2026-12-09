"""Generated arithmetic examples for fine-tuning and for evaluation.

Everything is computed, so the answers are always right. About one addition or
subtraction in twenty is held out: it never appears in training, so evaluation
measures calculating rather than remembering.
"""
import hashlib
import random

_SIGNS = {"+": ("+", "plus", "dodać"), "-": ("-", "minus", "odjąć"),
          "*": ("*", "razy", "x"), "/": ("/", "podzielić przez", ":")}
_QUESTIONS = (
    "Ile to {}?", "ile to {}?", "Ile jest {}?", "Policz {}.", "Oblicz {}.",
    "{} = ?", "{}=", "{}", "Ile wynosi {}?", "Podaj wynik {}.",
)
# (one, two to four, five and more)
_THINGS = (
    ("jabłko", "jabłka", "jabłek"), ("książkę", "książki", "książek"),
    ("monetę", "monety", "monet"), ("kredkę", "kredki", "kredek"),
    ("cukierek", "cukierki", "cukierków"), ("piłkę", "piłki", "piłek"),
)


def compute(sign: str, a: int, b: int) -> int:
    if sign == "+":
        return a + b
    if sign == "-":
        return a - b
    if sign == "*":
        return a * b
    if a % b:
        raise ValueError("division is not exact")
    return a // b


def is_held_out(sign: str, a: int, b: int) -> bool:
    if sign not in "+-":
        # Tables are small and meant to be memorized as a whole.
        return False
    digest = hashlib.sha256(f"{sign}:{a}:{b}".encode()).digest()
    return digest[0] % 20 == 0


def plural(count: int, forms) -> str:
    if count == 1:
        return forms[0]
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return forms[1]
    return forms[2]


def _draw(rng: random.Random, sign: str, limit: int) -> tuple[int, int]:
    if sign == "+":
        return rng.randint(0, limit), rng.randint(0, limit)
    if sign == "-":
        a = rng.randint(0, limit)
        return a, rng.randint(0, a)
    a, b = rng.randint(0, 10), rng.randint(0, 10)
    if sign == "*":
        return a, b
    b = max(1, b)
    return a * b, b


def _plain(rng, sign, a, b):
    word = rng.choices(_SIGNS[sign], weights=(8, 3, 1))[0]
    # "37+48" and "37 + 48" are both common.
    spaced = word.isalpha() and len(word) > 1 or " " in word or rng.random() < 0.8
    expression = f"{a} {word} {b}" if spaced else f"{a}{word}{b}"
    return {
        "prompt": rng.choice(_QUESTIONS).format(expression),
        "answer": f"{a} {sign} {b} = {compute(sign, a, b)}.",
    }


def _story(rng, sign, a, b):
    forms = rng.choice(_THINGS)
    result = compute(sign, a, b)
    have, change = f"{a} {plural(a, forms)}", f"{b} {plural(b, forms)}"
    if sign == "+":
        prompt = rng.choice((
            f"Mam {have} i dostaję jeszcze {change}. Ile mam razem?",
            f"Mam {have}. Dokładam {change}. Ile mam teraz?",
        ))
    else:
        prompt = rng.choice((
            f"Mam {have} i oddaję {change}. Ile mi zostało?",
            f"Mam {have}. Zabieram z tego {change}. Ile zostało?",
        ))
    return {"prompt": prompt,
            "answer": f"{a} {sign} {b} = {result}. Masz {result} {plural(result, forms)}."}


def generate_math_rows(count: int, seed: int = 42, held_out: bool = False) -> list[dict]:
    """Return ``count`` {"prompt", "answer"} rows; the same seed, the same rows."""
    rng = random.Random(seed)
    rows = []
    while len(rows) < count:
        kind = rng.random()
        # Subtraction and long numbers are the hardest, so they come most often.
        plus_minus = rng.choices("+-", weights=(4, 6))[0]
        if kind < 0.06:
            sign, limit, build = plus_minus, 20, _story
        elif kind < 0.16:
            sign, limit, build = rng.choice("*/"), 10, _plain
        elif kind < 0.26:
            sign, limit, build = plus_minus, 20, _plain
        elif kind < 0.58:
            sign, limit, build = plus_minus, 100, _plain
        else:
            sign, limit, build = plus_minus, 1000, _plain
        a, b = _draw(rng, sign, limit)
        if sign in "+-" and is_held_out(sign, a, b) != held_out:
            continue
        if build is _story and not b:
            continue
        rows.append(build(rng, sign, a, b))
    return rows
