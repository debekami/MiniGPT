import numpy as np

from minigpt.nn.losses import mse, mse_derivative

prediction = np.array([
    [2.0],
    [4.0],
    [6.0]
])

target = np.array([
    [1.0],
    [2.0],
    [3.0]
])

loss = mse(prediction, target)

print("Loss:", loss)
print("Loss shape:", np.shape(loss))

loss_gradient = mse_derivative(prediction, target)

print("Loss gradient: ", loss_gradient)
print("Loss gradient shape: ", loss_gradient.shape)