import numpy as np

from minigpt.nn.layers import Dense
from minigpt.nn.activations import relu, relu_derivative
from minigpt.nn.losses import mse, mse_derivative
from minigpt.optim.sgd import SGD

layer1 = Dense(input_size=1, output_size=4)
layer2 = Dense(input_size=4, output_size=1)

optimizer = SGD(learning_rate=0.01)

inputs = np.array([2.0])

hidden = layer1.forward(inputs)

print("Hidden: ", hidden)
print("Hidden shape: ", hidden.shape)

activated = relu(hidden)

output = layer2.forward(activated)

print("Activated:", activated)
print("Activated shape:", activated.shape)

print("Output:", output)
print("Output shape:", output.shape)

target = np.array([4.0])

loss = mse(output, target)
loss_gradient = mse_derivative(output, target)

print("Loss:", loss)
print("Loss gradient:", loss_gradient)

da = layer2.backward(loss_gradient)

dz = da * relu_derivative(hidden)

dx = layer1.backward(dz)

print("Weight: ", layer2.weight_gradients)
print("Weight shape: ", layer2.weight_gradients.shape)
print("Bias: ", layer2.bias_gradients)
print("Bias shape", layer2.bias_gradients.shape)
print("Input: ", da)
print("Input shape", da.shape)

print("dz: ", dz)
print("dz shape: ", dz.shape)

dw1, db1, dx = layer1.backward(dz)
print("dw1: ", dw1)
print("dw1 shape: ", dw1.shape)
print("db1: ", db1)
print("db1 shape: ", db1.shape)
print("dx: ", dx)
print("dx shape: ", dx.shape)

layer1.weights = optimizer.step(
    layer1.weights, dw1
)
layer1.bias = optimizer.step(
    layer1.bias, db1
)

layer2.weights = optimizer.step(
    layer2.weights, layer2.weight_gradients
)
layer2.bias = optimizer.step(
    layer2.bias, layer2.bias_gradients
)

new_hidden = layer1.forward(inputs)
new_activated = relu(new_hidden)
new_output = layer2.forward(new_activated)

new_loss = mse(new_output, target)

print("Old prediction:", output)
print("New prediction:", new_output)

print("Old loss:", loss)
print("New loss:", new_loss)