import numpy as np

from minigpt.nn.activations import ReLU

activation = ReLU()

inputs = np.array([-2.0, 3.0, -1.0, 5.0])

output = activation.forward(inputs)

gradient = np.array([1.0, 2.0, 3.0, 4.0])

input_gradients = activation.backward(gradient)

print("Output:", output)
print("Input gradients:", input_gradients)