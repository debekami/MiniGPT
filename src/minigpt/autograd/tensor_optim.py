import numpy as np

from minigpt.autograd.xp import get_xp
xp = get_xp()

from minigpt.autograd.tensor import Tensor


class SGD:
    def __init__(
        self,
        parameters: list[Tensor],
        learning_rate: float = 0.01
    ):
        self.parameters = parameters
        self.learning_rate = learning_rate

    def step(self):
        for parameter in self.parameters:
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
        weight_decay: float = 0.01
    ):
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        
        self.t = 0
        
        self.m = [
            xp.zeros_like(p.data)
            for p in self.parameters
        ]

        self.v = [
            xp.zeros_like(p.data)
            for p in self.parameters
        ]

    def step(self):
        self.t += 1

        for i, parameter in enumerate(self.parameters):
            gradient = parameter.grad

            self.m[i] = (
                self.beta1 * self.m[i]
                + (1 - self.beta1) * gradient
            )

            self.v[i] = (
                self.beta2 * self.v[i]
                + (1 - self.beta2) * gradient ** 2
            )

            m_hat = self.m[i] / (
                1 - self.beta1 ** self.t
            )

            v_hat = self.v[i] / (
                1 - self.beta2 ** self.t
            )

            parameter.data *= (
                1 - self.learning_rate * self.weight_decay
            )

            parameter.data -= (
                self.learning_rate
                * m_hat
                / (xp.sqrt(v_hat) + self.eps)
            )
            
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
        if (
            len(state["m"]) != len(self.parameters)
            or len(state["v"]) != len(self.parameters)
        ):
            raise ValueError("Optimizer state does not match the model parameters")

        moments = []
        variances = []
        for parameter, moment, variance in zip(
            self.parameters,
            state["m"],
            state["v"],
        ):
            if (
                moment.shape != parameter.data.shape
                or variance.shape != parameter.data.shape
            ):
                raise ValueError(
                    "Optimizer state tensor shape does not match the model"
                )
            moments.append(xp.asarray(moment, dtype=parameter.data.dtype))
            variances.append(xp.asarray(variance, dtype=parameter.data.dtype))

        self.learning_rate = state["learning_rate"]
        self.beta1 = state["beta1"]
        self.beta2 = state["beta2"]
        self.eps = state["eps"]
        self.weight_decay = state["weight_decay"]
        self.t = state["t"]
        self.m = moments
        self.v = variances
