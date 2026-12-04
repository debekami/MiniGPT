from minigpt.nn.layers import Dense
from minigpt.nn.activations import ReLU
from minigpt.nn.sequential import Sequential
from minigpt.nn.losses import mse, mse_derivative
from minigpt.optim.sgd import SGD

import numpy as np

model = Sequential([
    Dense(1, 4),
    ReLU(),
    Dense(4, 1)
])

optimizer = SGD(learning_rate=0.01)

for layer in model.layers:
    print(type(layer).__name__)
    
inputs = np.array([2.0])

output = model.forward(inputs)

print("Output: ", output)
print("Output shape: ", output.shape)

target = np.array([4.0])

loss = mse(output, target)
loss_gradient = mse_derivative(output, target)

input_gradients = model.backward(loss_gradient)

parameters = model.parameters()

print("Parameter groups:", len(parameters))

total_parameters = 0

for parameter, gradient in parameters:
    print("Parameter shape:", parameter.shape)
    print("Gradient shape:", gradient.shape)

    total_parameters += parameter.size

print("Total parameters:", total_parameters)
    
print("Loss:", loss)
print("Loss gradient:", loss_gradient)

print("Input gradients:", input_gradients)
print("Input gradients shape:", input_gradients.shape)

print("Layer 1 weight gradients:",
      model.layers[0].weight_gradients)

print("Layer 2 weight gradients:",
      model.layers[2].weight_gradients)

optimizer.step_model(model)

new_output = model.forward(inputs)
new_loss = mse(new_output, target)

print("Old prediction:", output)
print("New prediction:", new_output)

print("Old loss:", loss)
print("New loss:", new_loss)