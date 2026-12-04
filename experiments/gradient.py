import numpy as np

from minigpt.nn.losses import mse
from minigpt.nn.neuron import Neuron

neuron = Neuron(input_size=1)
neuron.weights = np.array([1.4])

inputs = np.array([5])
target = 10.0

h = 0.00001

loss_before = mse(neuron.forward(inputs), target)

neuron.weights[0] += h

loss_after = mse(neuron.forward(inputs), target)

gradient = (loss_after - loss_before) / h

neuron.weights[0] -= h

print(loss_before)
print(loss_after)
print(gradient)

learning_rate = 0.01

neuron.weights[0] -= learning_rate * gradient

prediction = neuron.forward(inputs)
loss = mse(prediction, target)

print("New weight:", neuron.weights[0])
print("New prediction:", prediction)
print("New loss:", loss)