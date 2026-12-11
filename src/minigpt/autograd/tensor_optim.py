import math
from numbers import Real

from minigpt.autograd.xp import get_xp

from minigpt.autograd.tensor import Tensor


class SGD:
    def __init__(
        self,
        parameters: list[Tensor],
        learning_rate: float = 0.01
    ):
        _validate_learning_rate(learning_rate)
        self.parameters = parameters
        self.learning_rate = learning_rate

    def step(self):
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            parameter.data -= self.learning_rate * parameter.grad

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()
            
class AdamW:
    def __init__(
        self,
        parameters: list[Tensor],
        learning_rate: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        decay_mask: list[bool] | None = None,
    ):
        _validate_adamw_hyperparameters(
            learning_rate, beta1, beta2, eps, weight_decay
        )
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.set_decay_mask(decay_mask)
        
        self.t = 0
        
        self.m = [
            get_xp().zeros_like(p.data)
            for p in self.parameters
        ]

        self.v = [
            get_xp().zeros_like(p.data)
            for p in self.parameters
        ]

    def set_decay_mask(self, decay_mask: list[bool] | None):
        """Choose which parameters get weight decay (None means all)."""
        if decay_mask is not None and len(decay_mask) != len(self.parameters):
            raise ValueError("decay_mask must have one entry per parameter")
        self.decay_mask = decay_mask

    def step(self):
        active_parameters = [
            (i, parameter)
            for i, parameter in enumerate(self.parameters)
            if parameter.grad is not None
        ]
        if not active_parameters:
            return
        for _, parameter in active_parameters:
            if parameter.grad.shape != parameter.data.shape:
                raise ValueError("Gradient shape does not match the parameter")

        self.t += 1

        xp = get_xp()
        step_size = self.learning_rate / (1 - self.beta1 ** self.t)
        v_correction = 1 - self.beta2 ** self.t
        decay = 1 - self.learning_rate * self.weight_decay

        for i, parameter in active_parameters:
            gradient = parameter.grad
            m, v = self.m[i], self.v[i]

            # Everything below reuses one buffer instead of allocating ~10.
            buffer = xp.multiply(gradient, 1 - self.beta1, dtype=m.dtype)
            m *= self.beta1
            m += buffer

            xp.multiply(gradient, gradient, out=buffer)
            buffer *= 1 - self.beta2
            v *= self.beta2
            v += buffer

            # buffer = step_size * m / (sqrt(v_hat) + eps)
            xp.divide(v, v_correction, out=buffer)
            xp.sqrt(buffer, out=buffer)
            buffer += self.eps
            xp.divide(m, buffer, out=buffer)
            buffer *= step_size

            if self.decay_mask is None or self.decay_mask[i]:
                parameter.data *= decay
            parameter.data -= buffer
            
    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()
            
    def state_dict(self):
        return {
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "t": self.t,
            "m": [m.copy() for m in self.m],
            "v": [v.copy() for v in self.v]
        }

    def load_state_dict(self, state):
        required = {
            "learning_rate", "beta1", "beta2", "eps", "weight_decay", "t", "m", "v"
        }
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError("Incomplete optimizer state")

        _validate_adamw_hyperparameters(
            state["learning_rate"],
            state["beta1"],
            state["beta2"],
            state["eps"],
            state["weight_decay"],
        )
        if isinstance(state["t"], bool) or not isinstance(state["t"], int) or state["t"] < 0:
            raise ValueError("Invalid optimizer step count")
        if not isinstance(state["m"], (list, tuple)) or not isinstance(
            state["v"], (list, tuple)
        ):
            raise ValueError("Optimizer moments must be sequences")
        if len(state["m"]) != len(self.parameters) or len(state["v"]) != len(self.parameters):
            raise ValueError("Optimizer state does not match the model parameters")

        moments = []
        variances = []
        for parameter, moment, variance in zip(
            self.parameters,
            state["m"],
            state["v"],
        ):
            moment_dtype = getattr(moment, "dtype", None)
            variance_dtype = getattr(variance, "dtype", None)
            if (
                moment_dtype is None
                or variance_dtype is None
                or not get_xp().issubdtype(moment_dtype, get_xp().floating)
                or not get_xp().issubdtype(variance_dtype, get_xp().floating)
            ):
                raise ValueError("Optimizer moments must have floating-point dtypes")
            if getattr(moment, "shape", None) != parameter.data.shape or getattr(
                variance, "shape", None
            ) != parameter.data.shape:
                raise ValueError(
                    "Optimizer state tensor shape does not match the model"
                )
            # Copies: step() updates the moments in place.
            moment = get_xp().array(moment, dtype=parameter.data.dtype)
            variance = get_xp().array(variance, dtype=parameter.data.dtype)
            if not bool(get_xp().all(get_xp().isfinite(moment))) or not bool(
                get_xp().all(get_xp().isfinite(variance))
            ):
                raise ValueError("Optimizer moments must be finite")
            if bool(get_xp().any(variance < 0)):
                raise ValueError("AdamW second moments cannot be negative")
            moments.append(moment)
            variances.append(variance)

        self.learning_rate = state["learning_rate"]
        self.beta1 = state["beta1"]
        self.beta2 = state["beta2"]
        self.eps = state["eps"]
        self.weight_decay = state["weight_decay"]
        self.t = state["t"]
        self.m = moments
        self.v = variances


def clip_grad_norm(parameters: list[Tensor], max_norm: float):
    """Scale gradients in place to a global L2 norm of at most max_norm.

    Returns the norm before clipping as a backend scalar; nothing here waits
    for the GPU.
    """
    if not _is_finite_real(max_norm) or max_norm <= 0:
        raise ValueError("max_norm must be finite and positive")
    xp = get_xp()
    gradients = [p.grad for p in parameters if p.grad is not None]
    norm = grad_norm(parameters)
    scale = xp.minimum(max_norm / (norm + 1e-6), 1.0)
    for gradient in gradients:
        gradient *= scale
    return norm


def grad_norm(parameters: list[Tensor]):
    """Global L2 norm of the gradients, as a backend scalar (no GPU wait)."""
    xp = get_xp()
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return xp.zeros((), dtype=xp.float32)
    return xp.sqrt(xp.stack([xp.vdot(g, g) for g in gradients]).sum())


def warmup_cosine(step, total_steps, peak, warmup_steps, min_ratio=0.1):
    """Learning rate for a 0-based step: linear warmup, then cosine decay."""
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    minimum = peak * min_ratio
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def _validate_learning_rate(learning_rate):
    if not _is_finite_real(learning_rate) or learning_rate < 0:
        raise ValueError("Learning rate must be finite and non-negative")


def _validate_adamw_hyperparameters(learning_rate, beta1, beta2, eps, weight_decay):
    _validate_learning_rate(learning_rate)
    if not _is_finite_real(beta1) or not 0 <= beta1 < 1:
        raise ValueError("beta1 must be finite and in [0, 1)")
    if not _is_finite_real(beta2) or not 0 <= beta2 < 1:
        raise ValueError("beta2 must be finite and in [0, 1)")
    if not _is_finite_real(eps) or eps <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not _is_finite_real(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")


def _is_finite_real(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
