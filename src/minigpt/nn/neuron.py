import numpy as np


class Neuron:
    def __init__(self, input_size: int):
        
        self.weights = np.random.randn(input_size) * 0.01
        self.bias = 0.0
        
    def forward(self, inputs):
        self.inputs = inputs
        
        result = np.dot(inputs, self.weights) + self.bias
        
        return result
    
    def backward(self, gradient):
        weight_gradients = gradient * self.inputs
        bias_gradient = gradient
        return weight_gradients, bias_gradient