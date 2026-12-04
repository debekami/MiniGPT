import numpy as np

from minigpt.nn.neuron import Neuron
from minigpt.optim.sgd import SGD
from minigpt.training.trainer import Trainer

X = np.array([
    [-2],
    [-1],
    [0],
    [1],
    [2]
])

y = np.array([4, 1, 0, 1, 4])

neuron = Neuron(1)

optimizer = SGD(learning_rate=0.01)

trainer = Trainer(neuron, optimizer)

history = trainer.fit(X, y, epochs=500)

print("Last loss:", history[-1])
print("Weights:", neuron.weights)
print("Bias:", neuron.bias)

for inputs, target in zip(X, y):
    prediction = neuron.forward(inputs)

    print(f"Input: {inputs} | Target: {target} | Prediction: {prediction:.4f}")