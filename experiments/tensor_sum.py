from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = a.sum()
b.backward()

print("Sum:", b.data)
print("Sum shape:", b.data.shape)

print("A gradients:")
print(a.grad)

c = (a ** 2).sum()
c.backward()

print("Squared sum:", c.data)

print("A gradients:")
print(a.grad)