from minigpt.autograd.value import Value
from minigpt.autograd.losses import mse

X = [1.0, 2.0, 3.0, 4.0, 5.0]
y = [5.0, 8.0, 11.0, 14.0, 17.0]

w = Value(0.0)
b = Value(0.0)

learning_rate = 0.01
epochs = 1000

for epoch in range(epochs):
    predictions = []

    for x in X:
        prediction = w * x + b
        predictions.append(prediction)

    loss = mse(predictions, y)

    loss.backward()
    
    w.data -= learning_rate * w.grad
    b.data -= learning_rate * b.grad

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch: {epoch + 1} | "
            f"Loss: {loss.data:.6f}"
        )

print("Weight:", w.data)
print("Bias:", b.data)