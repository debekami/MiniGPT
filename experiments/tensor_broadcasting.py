from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = Tensor([10, 20, 30])

c = a + b

print("Output:")
print(c.data)

c.backward()

print("A gradients:")
print(a.grad)

print("B gradients:")
print(b.grad)

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = Tensor(2.0)

c = a * b

c.backward()

print("\nScalar multiplication:")
print(c.data)

print("A gradients:")
print(a.grad)

print("B gradient:")
print(b.grad)

print("B gradient shape:", b.grad.shape)