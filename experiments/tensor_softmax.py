from minigpt.autograd.tensor import Tensor

a = Tensor([
    [2, 1, 0],
    [0, 3, 1]
])

b = a.softmax()

print("Probabilities:")
print(b.data)

print("Row sums:")
print(b.data.sum(axis=-1))

c = Tensor([1000, 1001, 1002])

print("\nStable softmax:")
print(c.softmax().data)

weights = Tensor([
    [1, 0, 0],
    [0, 1, 0]
])

loss = (b * weights).sum()
loss.backward()

print("\nGradients:")
print(a.grad)

print("Gradient row sums:")
print(a.grad.sum(axis=-1))