from minigpt.autograd.value import Value
from minigpt.autograd.optim import SGD

w = Value(2.0)
b = Value(1.0)

x = 3.0
target = 10.0

optimizer = SGD([w, b], learning_rate=0.1)

prediction = w * x + b
loss = (prediction - target) ** 2

loss.backward()

print("Weight gradient:", w.grad)
print("Bias gradient:", b.grad)

optimizer.step()

print("Weight:", w.data)
print("Bias:", b.data)

optimizer.zero_grad()

print("Weight gradient:", w.grad)
print("Bias gradient:", b.grad)