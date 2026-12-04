import random

from minigpt.autograd.mlp import MLP
from minigpt.autograd.optim import SGD
from minigpt.autograd.losses import mse

random.seed(42)

X = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
]

y = [0.0, 1.0, 1.0, 0.0]

model = MLP(2, [8, 1])

optimizer = SGD(
    model.parameters(),
    learning_rate=0.05
)

epochs = 1000

for epoch in range(epochs):
    predictions = []

    for x in X:
        prediction = model.forward(x)[0]
        predictions.append(prediction)

    loss = mse(predictions, y)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch: {epoch + 1} | "
            f"Loss: {loss.data:.6f}"
        )
        
print("\nPredictions:")

for inputs, target in zip(X, y):
    prediction = model.forward(inputs)[0]

    print(
        f"Input: {inputs} | "
        f"Target: {target} | "
        f"Prediction: {prediction.data:.6f}"
    )