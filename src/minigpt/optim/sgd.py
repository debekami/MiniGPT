
import math
from numbers import Real


class SGD:
    def __init__(self, learning_rate: float = 0.01):
        if (
            not isinstance(learning_rate, Real)
            or isinstance(learning_rate, bool)
            or not math.isfinite(learning_rate)
            or learning_rate < 0
        ):
            raise ValueError("Learning rate must be finite and non-negative")
        self.learning_rate = learning_rate
        
    def step(self, parameter, gradient):
        return parameter - self.learning_rate * gradient
    
    def step_model(self, model):
        for parameter, gradient in model.parameters():
            if gradient is None:
                continue
            if gradient.shape != parameter.shape:
                raise ValueError("Gradient shape does not match the parameter")
            parameter -= self.learning_rate * gradient
