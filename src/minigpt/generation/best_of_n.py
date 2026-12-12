"""Best-of-N sampling: spend more computation on one answer, not more training.

The model writes N answers to the same prompt and one of them is returned:

* when the answers end in a number (the result of a calculator call
  ``<<12 + 7=19>>`` or a written ``= 19``), the most common result wins
  (self-consistency, majority voting): a wrong path rarely reaches the same
  wrong number twice, while right paths agree;
* otherwise the answer whose tokens the model found most likely on average
  wins (likelihood reranking): the average, not the sum, so a short answer
  is not preferred only for being short.

``effort`` picks N: "low" is one answer, exactly as without Best-of-N.
N answers cost N times the time of one.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from minigpt.generation.generator import SampleScore
from minigpt.tools.calculator import CALL_END, CALL_START

EFFORTS = ("low", "medium", "high")
DEFAULT_EFFORT = "low"
DEFAULT_EFFORT_SAMPLES = {"low": 1, "medium": 4, "high": 16}
# Identical answers are useless: with N > 1 temperature 0 becomes this.
BEST_OF_N_TEMPERATURE = 0.7
MAX_SAMPLES = 64

_CALL_RESULT = re.compile(
    re.escape(CALL_START) + r"[^<>=\n]*=([^<>\n]*?)" + re.escape(CALL_END)
)
_WRITTEN_RESULT = re.compile(r"=\s*(-?\d[\d\s]*(?:[.,]\d+)?)")


def validate_effort(effort) -> str:
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
    return effort


def validate_effort_samples(samples) -> dict[str, int]:
    """A complete {effort: N} table with 1 <= N <= MAX_SAMPLES."""
    table = dict(DEFAULT_EFFORT_SAMPLES)
    for effort, count in dict(samples).items():
        validate_effort(effort)
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or not 1 <= count <= MAX_SAMPLES
        ):
            raise ValueError(f"samples for effort {effort!r} must be 1..{MAX_SAMPLES}")
        table[effort] = count
    return table


def parse_effort_samples(text: str) -> dict[str, int]:
    """"1,4,16" -> {"low": 1, "medium": 4, "high": 16}."""
    parts = [part.strip() for part in str(text).split(",")]
    if len(parts) != len(EFFORTS):
        raise ValueError("give three numbers: low,medium,high (e.g. 1,4,16)")
    try:
        counts = [int(part) for part in parts]
    except ValueError as error:
        raise ValueError("give three whole numbers: low,medium,high") from error
    return validate_effort_samples(dict(zip(EFFORTS, counts)))


def sampling_temperature(temperature: float, samples: int) -> float:
    if samples > 1 and temperature <= 0:
        return BEST_OF_N_TEMPERATURE
    return temperature


def _normalize_number(text: str) -> str | None:
    text = text.strip().replace(" ", "").replace(",", ".")
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    # 5, 5.0 and 5.00 are one answer.
    return format(value.normalize(), "f") if value else "0"


def numeric_result(continuation: str) -> str | None:
    """The final number of an answer, normalized, or None.

    The last calculator result wins; without a call, the last number written
    after "=". A refused calculation ("?") is no result.
    """
    calls = _CALL_RESULT.findall(continuation)
    for result in reversed(calls):
        number = _normalize_number(result)
        if number is not None:
            return number
    if calls:
        return None
    written = _WRITTEN_RESULT.findall(continuation)
    return _normalize_number(written[-1]) if written else None


@dataclass
class Candidate:
    text: str  # the whole generated text (prompt and continuation)
    continuation: str
    score: SampleScore
    trace: list | None = None


@dataclass
class Selection:
    index: int
    method: str  # "single", "majority" or "likelihood"
    samples: int
    votes: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "method": self.method,
            "samples": self.samples,
            "votes": dict(self.votes),
        }


def select(candidates: list[Candidate]) -> Selection:
    """Pick the answer to return; see the module description."""
    if not candidates:
        raise ValueError("Best-of-N needs at least one answer")
    if len(candidates) == 1:
        return Selection(0, "single", 1)

    def likelihood(index):
        mean = candidates[index].score.mean_logprob
        return mean if not math.isnan(mean) else float("-inf")

    results = [numeric_result(candidate.continuation) for candidate in candidates]
    with_number = [index for index, result in enumerate(results) if result is not None]
    # Voting needs a number in at least half of the answers (and two of them).
    if len(with_number) >= max(2, math.ceil(len(candidates) / 2)):
        groups: dict[str, list[int]] = {}
        for index in with_number:
            groups.setdefault(results[index], []).append(index)
        # Most votes first; a tie goes to the group with the likeliest answer.
        winner = max(
            groups,
            key=lambda value: (len(groups[value]), max(map(likelihood, groups[value]))),
        )
        best = max(groups[winner], key=likelihood)
        votes = {value: len(members) for value, members in groups.items()}
        return Selection(best, "majority", len(candidates), votes)

    best = max(range(len(candidates)), key=likelihood)
    return Selection(best, "likelihood", len(candidates))


def best_of_n(
    sample: Callable[[], Candidate],
    samples: int,
    should_stop: Callable[[], bool] | None = None,
) -> tuple[Candidate, Selection]:
    """Draw up to ``samples`` answers with ``sample()`` and select one.

    ``should_stop`` ends the drawing early (a user pressed stop); the answer
    is then chosen from those written so far.
    """
    candidates = []
    for _ in range(samples):
        candidates.append(sample())
        if should_stop is not None and should_stop():
            break
    selection = select(candidates)
    return candidates[selection.index], selection
