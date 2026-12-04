from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = a.transpose()

weights = Tensor([
    [2, 3],
    [4, 5],
    [6, 7]
])

loss = (b * weights).sum()
loss.backward()

print("Original:")
print(a.data)

print("Transposed:")
print(b.data)

print("Loss:", loss.data)

print("B gradients:")
print(b.grad)

print("A gradients:")
print(a.grad)