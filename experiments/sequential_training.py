import numpy as np

from minigpt.nn.layers import Dense
from minigpt.nn.activations import ReLU
from minigpt.nn.sequential import Sequential
from minigpt.nn.initializers import he_normal
from minigpt.optim.sgd import SGD
from minigpt.training.trainer import Trainer

np.random.seed(42)

model = Sequential([
    Dense(1, 4),
    ReLU(),
    Dense(4, 1)
])

model.layers[0].weights = he_normal(1, 4)

optimizer = SGD(learning_rate=0.01)

trainer = Trainer(model, optimizer)

X = np.array([
    [-2.0],
    [-1.0],
    [0.0],
    [1.0],
    [2.0]
])

y = np.array([
    [4.0],
    [1.0],
    [0.0],
    [1.0],
    [4.0]
])

history = trainer.fit(
    X, y,
    epochs=1000,
    batch_size=2,
    shuffle=True
)
print(history[-1])

for inputs, target in zip(X, y):
    prediction = model.forward(inputs)
    
    print(inputs, target, prediction)
    