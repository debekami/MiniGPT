"""Mixed precision: matrix products in float16, everything else in float32.

On a T4 a float16 matrix product runs on tensor cores, several times faster
than in float32, and float16 activations take half the memory. Precision is
kept where it matters:

* the weights the optimizer updates stay float32 ("master weights"); each
  Linear casts its weights to float16 only for the product,
* the residual stream, LayerNorm, softmax and the loss stay float32,
* gradients are multiplied by a loss scale before backward, so small values
  do not round to zero in float16, and divided by it before the optimizer
  step. If a gradient overflowed (inf/NaN), the step is skipped and the scale
  halves; after ``growth_interval`` good steps it doubles again.

With NumPy (CPU) float16 has no fast matrix product, so mixed precision is
meant for the GPU; on the CPU it only serves the tests.
"""

import math
from contextlib import contextmanager

from minigpt.autograd.xp import get_xp

_autocast_enabled = False


def is_autocast_enabled() -> bool:
    return _autocast_enabled


@contextmanager
def autocast(enabled: bool = True):
    """Run Linear layers (and what follows them) in float16 inside the block."""
    global _autocast_enabled

    previous = _autocast_enabled
    _autocast_enabled = bool(enabled)
    try:
        yield
    finally:
        _autocast_enabled = previous


class GradScaler:
    def __init__(
        self,
        init_scale: float = 2.0 ** 16,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ):
        if not math.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("init_scale must be finite and positive")
        if growth_factor <= 1:
            raise ValueError("growth_factor must be greater than 1")
        if not 0 < backoff_factor < 1:
            raise ValueError("backoff_factor must be in (0, 1)")
        if growth_interval < 1:
            raise ValueError("growth_interval must be >= 1")
        self.scale = float(init_scale)
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self.good_steps = 0
        self.skipped_steps = 0

    def unscale_(self, parameters):
        """Divide the gradients by the scale, in place."""
        inverse = 1.0 / self.scale
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad *= inverse

    def update(self, grad_norm) -> bool:
        """Return True if the step may be taken; adjust the scale.

        ``grad_norm`` is the norm of the unscaled gradients. Reading it waits
        for the GPU once per optimizer step.
        """
        finite = bool(get_xp().isfinite(grad_norm))
        if not finite:
            self.scale *= self.backoff_factor
            self.good_steps = 0
            self.skipped_steps += 1
            return False
        self.good_steps += 1
        if self.good_steps >= self.growth_interval:
            self.scale *= self.growth_factor
            self.good_steps = 0
        return True

    def state_dict(self):
        return {"scale": self.scale, "good_steps": self.good_steps}

    def load_state_dict(self, state):
        scale = float(state["scale"])
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid loss scale")
        self.scale = scale
        self.good_steps = int(state.get("good_steps", 0))
