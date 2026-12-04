import random

from minigpt.autograd.mlp import MLP
from minigpt.autograd.optim import SGD
from minigpt.autograd.trainer import Trainer

random.seed(42)

X = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
]

y = [0.0, 1.0, 1.0, 0.0]

model = MLP(2, [8, 1])
optimizer = SGD(model.parameters(), learning_rate=0.05)

trainer = Trainer(model, optimizer)

history = trainer.fit(X, y, epochs=1000)

print("History length:", len(history))
print("Initial loss:", history[0])
print("Final loss:", history[-1])