"""Date and time the model can ask for while it writes an answer.

Same calls as the calculator: the model writes ``<<godzina=`` and stops at
"="; the generator writes the current time and the end of the call for it,
``14:36>>``, and the model copies it into the sentence:

    <<godzina=14:36>>Jest 14:36.

A model knows nothing about "now" from its training text, so without the
tool it can only guess. The names it can ask for are in CLOCK_CALLS.
Times are local to the computer that runs the model; MINIGPT_TIMEZONE (for
example "Europe/Warsaw") overrides that.
"""
import os
from datetime import datetime

MONTHS_GENITIVE = (
    "stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca",
    "sierpnia", "września", "października", "listopada", "grudnia",
)
MONTHS = (
    "styczeń", "luty", "marzec", "kwiecień", "maj", "czerwiec", "lipiec",
    "sierpień", "wrzesień", "październik", "listopad", "grudzień",
)
WEEKDAYS = (
    "poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela",
)

CLOCK_CALLS = {
    "godzina": lambda now: f"{now.hour}:{now.minute:02d}",
    "data": lambda now: f"{now.day} {MONTHS_GENITIVE[now.month - 1]} {now.year}",
    "dzień": lambda now: WEEKDAYS[now.weekday()],
    "miesiąc": lambda now: MONTHS[now.month - 1],
    "rok": lambda now: str(now.year),
}
# Spellings without Polish letters, which a model may also write.
_ALIASES = {"dzien": "dzień", "miesiac": "miesiąc"}


def current_time() -> datetime:
    zone = os.environ.get("MINIGPT_TIMEZONE", "").strip()
    if zone:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            return datetime.now(ZoneInfo(zone))
        except (ZoneInfoNotFoundError, ValueError):
            # An unknown zone (or no tzdata on Windows): local time below.
            zone = ""
    # The clock of the computer that runs the model, as its user sees it.
    return datetime.now()  # noqa: DTZ005


def clock_value(name: str, now: datetime | None = None) -> str | None:
    """Value of a clock call (``"godzina"``, ``"data"``, ...) or None."""
    name = name.strip().casefold()
    name = _ALIASES.get(name, name)
    function = CLOCK_CALLS.get(name)
    if function is None:
        return None
    return function(now or current_time())
