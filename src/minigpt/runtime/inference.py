from __future__ import annotations

import math
import numbers
import threading
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from minigpt.autograd.xp import is_gpu, set_gpu
from minigpt.generation.best_of_n import (
    DEFAULT_EFFORT,
    Candidate,
    best_of_n,
    sampling_temperature,
    validate_effort,
    validate_effort_samples,
)
from minigpt.generation.generator import generate
from minigpt.generation.sampling import validate_top_p
from minigpt.serialization.checkpoint import load_checkpoint
from minigpt.tokenizer.bpe import BPETokenizer
from minigpt.tokenizer.character import Tokenizer
from minigpt.tools.calculator import calculator_for


# Absolute safety cap shared with API settings. Per-deployment settings may lower it.
HARD_MAX_NEW_TOKENS = 512
MAX_QUEUED_GENERATIONS = 3


class GenerationQueueFullError(RuntimeError):
    """Raised when all generation slots and waiting places are occupied."""

    def __init__(self) -> None:
        super().__init__(
            "Generation queue is full; try again when a generation finishes."
        )


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling options for inference, using the current CLI defaults."""

    max_new_tokens: int = 96
    temperature: float = 0.0
    top_k: int | None = 10
    repetition_penalty: float = 1.3  # 1.0 turns it off
    # Nucleus sampling, e.g. 0.9; None turns it off. Only with temperature > 0.
    top_p: float | None = None
    # The model may call the calculator (minigpt.tools.calculator).
    calculator: bool = True
    # Best-of-N (minigpt.generation.best_of_n): "low" is one answer,
    # "medium" and "high" several, of which the best one is returned.
    effort: str = DEFAULT_EFFORT

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, numbers.Integral)
            or self.max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a non-negative integer")
        try:
            temperature = float(self.temperature)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("temperature must be a finite non-negative number") from error
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, numbers.Real)
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be a finite non-negative number")
        if self.top_k is not None and (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, numbers.Integral)
            or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer or None")

        if (
            isinstance(self.repetition_penalty, bool)
            or not isinstance(self.repetition_penalty, numbers.Real)
            or not math.isfinite(self.repetition_penalty)
            or self.repetition_penalty < 1
        ):
            raise ValueError("repetition_penalty must be a finite number >= 1")

        top_p = validate_top_p(self.top_p)

        if not isinstance(self.calculator, bool):
            raise TypeError("calculator must be True or False")
        validate_effort(self.effort)

        object.__setattr__(self, "max_new_tokens", int(self.max_new_tokens))
        object.__setattr__(self, "temperature", temperature)
        if self.top_k is not None:
            object.__setattr__(self, "top_k", int(self.top_k))
        object.__setattr__(self, "top_p", top_p)


class InferenceRuntime:
    """A loaded GPT checkpoint and its serialized text-generation entrypoint."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        checkpoint_path: str | Path,
        device: str,
        generation: GenerationConfig | None = None,
        effort_samples: dict[str, int] | None = None,
    ) -> None:
        if device not in ("cpu", "gpu"):
            raise ValueError("device must be 'cpu' or 'gpu'")
        if generation is not None and not isinstance(generation, GenerationConfig):
            raise TypeError("generation must be a GenerationConfig or None")

        # Answers drawn per effort level, e.g. {"low": 1, "medium": 4, "high": 16}.
        self.effort_samples = validate_effort_samples(effort_samples or {})
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        self.device = device
        self.generation = generation if generation is not None else GenerationConfig()
        self._generation_condition = threading.Condition()
        self._generation_active = False
        self._generation_waiters: deque[object] = deque()
        self._generation_local = threading.local()
        self.model.set_training(False)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str = "cpu",
        generation: GenerationConfig | None = None,
        effort_samples: dict[str, int] | None = None,
    ) -> InferenceRuntime:
        if device not in ("cpu", "gpu"):
            raise ValueError("device must be 'cpu' or 'gpu'")
        if generation is not None and not isinstance(generation, GenerationConfig):
            raise TypeError("generation must be a GenerationConfig or None")

        previous_device = "gpu" if is_gpu() else "cpu"
        set_gpu(device == "gpu")
        try:
            model, tokenizer = load_checkpoint(str(checkpoint_path))
        except Exception:
            # A failed load should not leave the rest of the process on a
            # backend that was selected only for this unsuccessful runtime.
            try:
                set_gpu(previous_device == "gpu")
            except RuntimeError:
                pass
            raise

        return cls(
            model=model,
            tokenizer=tokenizer,
            checkpoint_path=checkpoint_path,
            device=device,
            generation=generation,
            effort_samples=effort_samples,
        )

    @property
    def info(self) -> dict[str, str | int]:
        if isinstance(self.tokenizer, BPETokenizer):
            tokenizer_type = "bpe"
        elif isinstance(self.tokenizer, Tokenizer):
            tokenizer_type = "char"
        else:
            tokenizer_type = type(self.tokenizer).__name__

        return {
            "checkpoint_path": str(self.checkpoint_path),
            "device": self.device,
            "parameter_count": sum(
                parameter.data.size for parameter in self.model.parameters()
            ),
            "context_length": self.model.context_length,
            "vocab_size": self.tokenizer.vocab_size,
            "tokenizer_type": tokenizer_type,
        }

    def generate_text(
        self,
        prompt: str,
        generation: GenerationConfig | None = None,
        on_text: Callable[[str], None] | None = None,
        trace: list | None = None,
        selection: dict | None = None,
    ) -> str:
        """Return the prompt with the answer.

        With an effort of more than one sample (Best-of-N) ``on_text`` gets
        "" while the answers are drawn (returning True still stops), then the
        chosen answer once; ``trace`` gets the chosen answer's tokens.
        ``selection``, a dict, gets how the answer was chosen.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if generation is not None and not isinstance(generation, GenerationConfig):
            raise TypeError("generation must be a GenerationConfig or None")

        with self.generation_request():
            active_generation = (
                generation if generation is not None else self.generation
            )
            if active_generation.max_new_tokens > HARD_MAX_NEW_TOKENS:
                raise ValueError(
                    "max_new_tokens cannot exceed the hard limit "
                    f"({HARD_MAX_NEW_TOKENS})"
                )
            top_k = active_generation.top_k
            if top_k is not None:
                top_k = min(top_k, self.tokenizer.vocab_size)
            samples = self.effort_samples[active_generation.effort]
            if selection is not None:
                selection.update(
                    effort=active_generation.effort,
                    samples=1,
                    method="single",
                    temperature=active_generation.temperature,
                )
            if samples == 1:
                return generate(
                    self.model,
                    self.tokenizer,
                    prompt,
                    max_new_tokens=active_generation.max_new_tokens,
                    temperature=active_generation.temperature,
                    top_k=top_k,
                    top_p=active_generation.top_p,
                    repetition_penalty=active_generation.repetition_penalty,
                    **({} if on_text is None else {"on_text": on_text}),
                    **({} if trace is None else {"trace": trace}),
                    **({"tool": calculator_for(prompt)} if active_generation.calculator else {}),
                )
            return self._best_of_n(
                prompt, active_generation, samples, top_k, on_text, trace, selection
            )

    def _best_of_n(
        self, prompt, generation, samples, top_k, on_text, trace, selection
    ) -> str:
        temperature = sampling_temperature(generation.temperature, samples)
        stopped = False

        def poll(_text):
            # No partial answer is shown: which one wins is known at the end.
            nonlocal stopped
            if on_text is not None and on_text("") is True:
                stopped = True
                return True
            return None

        def draw() -> Candidate:
            sample_trace = [] if trace is not None else None
            text, score = generate(
                self.model,
                self.tokenizer,
                prompt,
                max_new_tokens=generation.max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=generation.top_p,
                repetition_penalty=generation.repetition_penalty,
                on_text=poll,
                trace=sample_trace,
                return_logprobs=True,
                # Every answer gets its own tools.
                **({"tool": calculator_for(prompt)} if generation.calculator else {}),
            )
            return Candidate(text, text[len(prompt):], score, sample_trace)

        chosen, chosen_by = best_of_n(draw, samples, should_stop=lambda: stopped)
        if trace is not None:
            trace.extend(chosen.trace)
        if on_text is not None:
            on_text(chosen.continuation)
        if selection is not None:
            selection.update(
                chosen_by.as_dict(),
                effort=generation.effort,
                temperature=temperature,
                mean_logprob=chosen.score.mean_logprob,
            )
        return chosen.text

    @contextmanager
    def generation_request(self):
        """Reserve one bounded generation slot, allowing nested runtime calls."""
        depth = getattr(self._generation_local, "depth", 0)
        if depth:
            self._generation_local.depth = depth + 1
            try:
                yield
            finally:
                self._generation_local.depth = depth
            return

        self._acquire_generation_slot()
        self._generation_local.depth = 1
        try:
            yield
        finally:
            self._generation_local.depth = 0
            with self._generation_condition:
                self._generation_active = False
                self._generation_condition.notify_all()

    def _acquire_generation_slot(self) -> None:
        with self._generation_condition:
            if not self._generation_active and not self._generation_waiters:
                self._generation_active = True
                return
            if len(self._generation_waiters) >= MAX_QUEUED_GENERATIONS:
                raise GenerationQueueFullError()

            ticket = object()
            self._generation_waiters.append(ticket)
            try:
                while (
                    self._generation_active
                    or not self._generation_waiters
                    or self._generation_waiters[0] is not ticket
                ):
                    self._generation_condition.wait()
                self._generation_waiters.popleft()
                self._generation_active = True
            except BaseException:
                self._generation_waiters.remove(ticket)
                self._generation_condition.notify_all()
                raise
