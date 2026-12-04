import numpy as np

from minigpt.nn.layers import Dense

layer = Dense(2, 3)

inputs = np.array([
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0],
    [7.0, 8.0]
])

output = layer.forward(inputs)

print("Inputs shape: ", inputs.shape)
print("Weights shape: ", layer.weights.shape)
print("Bias shape: ", layer.bias.shape)
print("Output: ", output)
print("Output shape: ", output.shape)

gradient = np.array([
    [1.0, 2.0, 3.0],
    [1.0, 2.0, 3.0],
    [1.0, 2.0, 3.0],
    [1.0, 2.0, 3.0]
])

weight_gradients = inputs.T @ gradient
print("Weight gradients: ", weight_gradients)
print("Weight gradients shape: ", weight_gradients.shape)

bias_gradients = np.sum(gradient, axis=0)
print("Bias gradients: ", bias_gradients)
print("Bias gradients shape: ", bias_gradients.shape)

input_gradients = gradient @ layer.weights.T
print("Input gradients: ", input_gradients)
print("Input gradients shape: ", input_gradients.shape)

input_gradients = layer.backward(gradient)

print("Weight gradients:", layer.weight_gradients)
print("Bias gradients:", layer.bias_gradients)
print("Input gradients:", input_gradients)