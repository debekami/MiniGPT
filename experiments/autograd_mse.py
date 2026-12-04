from minigpt.autograd.value import Value
from minigpt.autograd.losses import mse

predictions = [
    Value(2.0),
    Value(4.0),
    Value(6.0)
]

targets = [3.0, 6.0, 9.0]

loss = mse(predictions, targets)

loss.backward()

print("Loss:", loss.data)

for prediction in predictions:
    print("Gradient:", prediction.grad)