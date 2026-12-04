from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = Tensor([
    [1, 2],
    [3, 4],
    [5, 6]
])

c = a @ b
loss = c.sum()

loss.backward()

print("Output:")
print(c.data)

print("Loss:", loss.data)

print("A gradients:")
print(a.grad)

print("B gradients:")
print(b.grad)

print("A gradient shape:", a.grad.shape)
print("B gradient shape:", b.grad.shape)