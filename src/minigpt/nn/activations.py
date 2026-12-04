import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (np.asarray(x) > 0).astype(float)

class ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        
        return relu(inputs)
    
    def backward(self, gradient):
        return gradient * relu_derivative(self.inputs)
    
    def parameters(self):
        return []