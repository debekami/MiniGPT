import math
from numbers import Real


class EarlyStopping:
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0
    ):
        self._validate_configuration(patience, min_delta)
        self.patience = patience
        self.min_delta = min_delta
        self.reset()

    def reset(self):
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, loss: float):
        if not math.isfinite(loss):
            raise ValueError("Validation loss must be finite")
        improved = loss < self.best_loss - self.min_delta

        if improved:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return improved

    def state_dict(self):
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state):
        required = {"patience", "min_delta", "best_loss", "counter", "should_stop"}
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError("Incomplete early stopping state")
        self._validate_configuration(state["patience"], state["min_delta"])
        best_loss = state["best_loss"]
        if not isinstance(best_loss, Real) or math.isnan(best_loss):
            raise ValueError("Invalid early stopping best loss")
        counter = state["counter"]
        if isinstance(counter, bool) or not isinstance(counter, int) or counter < 0:
            raise ValueError("Invalid early stopping counter")
        if not isinstance(state["should_stop"], bool):
            raise ValueError("Invalid early stopping flag")

        self.patience = state["patience"]
        self.min_delta = state["min_delta"]
        self.best_loss = float(best_loss)
        self.counter = counter
        self.should_stop = state["should_stop"]

    @staticmethod
    def _validate_configuration(patience, min_delta):
        if isinstance(patience, bool) or not isinstance(patience, int) or patience <= 0:
            raise ValueError("patience must be a positive integer")
        if (
            not isinstance(min_delta, Real)
            or isinstance(min_delta, bool)
            or not math.isfinite(min_delta)
            or min_delta < 0
        ):
            raise ValueError("min_delta must be finite and non-negative")
