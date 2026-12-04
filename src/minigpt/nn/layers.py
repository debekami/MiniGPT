import numpy as np


class Dense:
    def __init__(self, input_size: int, output_size: int):
        self.weights = np.random.randn(input_size, output_size) * 0.01

        self.bias = np.zeros(output_size)
        
    def forward(self, inputs):
        self.inputs = inputs

        return inputs @ self.weights + self.bias
    
    def backward(self, gradient):
        if self.inputs.ndim == 1:
            self.weight_gradients = np.outer(self.inputs, gradient)
            self.bias_gradients = gradient
            
        elif self.inputs.ndim == 2:
            self.weight_gradients = self.inputs.T @ gradient
            self.bias_gradients = np.sum(gradient, axis=0)
        
        input_gradients = gradient @ self.weights.T
        
        return input_gradients
    
    def parameters(self):
        return [(self.weights, self.weight_gradients), (self.bias, self.bias_gradients)]