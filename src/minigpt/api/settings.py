from __future__ import annotations

import numbers
import os
from dataclasses import dataclass
from pathlib import Path

from minigpt.generation.best_of_n import (
    DEFAULT_EFFORT,
    DEFAULT_EFFORT_SAMPLES,
    parse_effort_samples,
    validate_effort_samples,
)
from minigpt.runtime import GenerationConfig
from minigpt.runtime.inference import HARD_MAX_NEW_TOKENS


DEFAULT_CHECKPOINT = "checkpoints/MiniGPTv2_SFT2"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "minigpt.sqlite3"
DEFAULT_MAX_NEW_TOKENS = 96
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_K = 10
DEFAULT_TOP_P = None
DEFAULT_REPETITION_PENALTY = 1.3
DEFAULT_MAX_ALLOWED_NEW_TOKENS = HARD_MAX_NEW_TOKENS


def _environment_integer(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _environment_float(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error


def _environment_top_k() -> int | None:
    raw_value = os.environ.get("MINIGPT_TOP_K")
    if raw_value is None:
        return DEFAULT_TOP_K
    if raw_value.strip().lower() in {"none", "null"}:
        return None
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError("MINIGPT_TOP_K must be a positive integer or 'none'") from error


def _environment_top_p() -> float | None:
    raw_value = os.environ.get("MINIGPT_TOP_P")
    if raw_value is None:
        return DEFAULT_TOP_P
    if raw_value.strip().lower() in {"none", "null"}:
        return None
    try:
        return float(raw_value)
    except ValueError as error:
        raise ValueError("MINIGPT_TOP_P must be a number in (0, 1] or 'none'") from error


def _environment_effort_samples() -> dict[str, int]:
    raw_value = os.environ.get("MINIGPT_EFFORT_SAMPLES")
    if raw_value is None:
        return dict(DEFAULT_EFFORT_SAMPLES)
    try:
        return parse_effort_samples(raw_value)
    except ValueError as error:
        raise ValueError(
            "MINIGPT_EFFORT_SAMPLES must be three numbers low,medium,high, e.g. 1,4,16"
        ) from error


@dataclass(frozen=True)
class AppSettings:
    checkpoint: Path | str = DEFAULT_CHECKPOINT
    database_path: Path | str = DEFAULT_DATABASE_PATH
    device: str = "cpu"
    model_id: str = "minigpt"
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_k: int | None = DEFAULT_TOP_K
    max_allowed_new_tokens: int = DEFAULT_MAX_ALLOWED_NEW_TOKENS
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    top_p: float | None = DEFAULT_TOP_P
    # Best-of-N: the default effort and the answers drawn per effort level.
    effort: str = DEFAULT_EFFORT
    effort_samples: dict | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.checkpoint, (str, os.PathLike))
            or not str(self.checkpoint).strip()
        ):
            raise ValueError("MINIGPT_CHECKPOINT cannot be empty")
        checkpoint = Path(self.checkpoint).expanduser()
        if (
            not isinstance(self.database_path, (str, os.PathLike))
            or not str(self.database_path).strip()
        ):
            raise ValueError("MINIGPT_DATABASE_PATH cannot be empty")
        database_path = Path(self.database_path).expanduser()
        if not isinstance(self.device, str) or self.device not in {"cpu", "gpu"}:
            raise ValueError("MINIGPT_DEVICE must be 'cpu' or 'gpu'")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("MINIGPT_MODEL_ID cannot be empty")
        if (
            isinstance(self.max_allowed_new_tokens, bool)
            or not isinstance(self.max_allowed_new_tokens, numbers.Integral)
            or self.max_allowed_new_tokens < 0
        ):
            raise ValueError("max_allowed_new_tokens must be a non-negative integer")
        if self.max_allowed_new_tokens > HARD_MAX_NEW_TOKENS:
            raise ValueError(
                "max_allowed_new_tokens cannot exceed the hard limit "
                f"({HARD_MAX_NEW_TOKENS})"
            )

        generation = GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            effort=self.effort,
        )
        if generation.max_new_tokens > self.max_allowed_new_tokens:
            raise ValueError(
                "max_new_tokens cannot exceed max_allowed_new_tokens"
            )

        object.__setattr__(self, "checkpoint", checkpoint)
        object.__setattr__(self, "database_path", database_path)
        object.__setattr__(self, "max_new_tokens", generation.max_new_tokens)
        object.__setattr__(self, "temperature", generation.temperature)
        object.__setattr__(self, "top_k", generation.top_k)
        object.__setattr__(self, "top_p", generation.top_p)
        object.__setattr__(
            self, "effort_samples", validate_effort_samples(self.effort_samples or {})
        )
        object.__setattr__(self, "model_id", self.model_id.strip())

    @classmethod
    def from_env(cls) -> AppSettings:
        checkpoint = os.environ.get("MINIGPT_CHECKPOINT", DEFAULT_CHECKPOINT)
        database_path = os.environ.get(
            "MINIGPT_DATABASE_PATH", str(DEFAULT_DATABASE_PATH)
        )
        device = os.environ.get("MINIGPT_DEVICE", "cpu").strip().lower()
        model_id = os.environ.get("MINIGPT_MODEL_ID", "minigpt")
        max_allowed_new_tokens = _environment_integer(
            "MINIGPT_MAX_ALLOWED_NEW_TOKENS",
            DEFAULT_MAX_ALLOWED_NEW_TOKENS,
        )
        default_max_new_tokens = min(
            DEFAULT_MAX_NEW_TOKENS,
            max_allowed_new_tokens,
        )
        max_new_tokens = _environment_integer(
            "MINIGPT_MAX_NEW_TOKENS", default_max_new_tokens
        )
        temperature = _environment_float(
            "MINIGPT_TEMPERATURE", DEFAULT_TEMPERATURE
        )
        top_k = _environment_top_k()
        return cls(
            checkpoint=checkpoint,
            database_path=database_path,
            device=device,
            model_id=model_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=_environment_top_p(),
            max_allowed_new_tokens=max_allowed_new_tokens,
            repetition_penalty=_environment_float(
                "MINIGPT_REPETITION_PENALTY", DEFAULT_REPETITION_PENALTY
            ),
            effort=os.environ.get("MINIGPT_EFFORT", DEFAULT_EFFORT).strip().lower(),
            effort_samples=_environment_effort_samples(),
        )

    @property
    def generation(self) -> GenerationConfig:
        return GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            effort=self.effort,
        )
