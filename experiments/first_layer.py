import numpy as np

from minigpt.nn.layers import Dense

layer = Dense(input_size=2, output_size=3)

layer.weights = np.array([
    [0.5,  0.2, -0.3],
    [0.8, -0.4,  0.6]
])

layer.bias = np.array([0.1, 0.2, 0.3])

inputs = np.array([2, 3])

output = layer.forward(inputs)

gradient = np.array([-1.0, 2.0, -3.0])

input_gradients = layer.backward(gradient)

print("Weight gradients:", layer.weight_gradients)
print("Bias gradients:", layer.bias_gradients)
print("Input gradients:", input_gradients)

print("Input gradients: ", input_gradients)
print("Input gradients shape: ", input_gradients.shape)

print("Output:", output)
print("Output shape:", output.shape)