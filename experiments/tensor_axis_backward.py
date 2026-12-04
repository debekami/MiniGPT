from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = a.sum(axis=1)

weights = Tensor([2, 3])

c = (b * weights).sum()

c.backward()

print("Output:", c.data)

print("A gradients:")
print(a.grad)

print("B gradients:")
print(b.grad)

print("Weights gradients:")
print(weights.grad)