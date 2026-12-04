import numpy as np

from minigpt.nn.neuron import Neuron
from minigpt.nn.losses import mse

neuron = Neuron(input_size=1)

neuron.weights = np.array([1.4])

inputs = np.array([5])

result = neuron.forward(inputs)

target = 10.0

loss = mse(result, target)

print("Inputs:", inputs)
print("Weights:", neuron.weights)
print("Bias:", neuron.bias)
print("Output:", result)
print("Target:", target)
print("Loss:", loss)