import random

from minigpt.autograd.value import Value


class Neuron:
    def __init__(self, input_size: int):
        self.weights = [
            Value(random.uniform(-1.0, 1.0))
            for _ in range(input_size)
        ]
        self.bias = Value(0.0)

    def forward(self, inputs):
        output = Value(0.0)
        
        for x, w in zip(inputs, self.weights):
            output += x * w
            
        return output + self.bias

    def parameters(self):
        return self.weights + [self.bias]