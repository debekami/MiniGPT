from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = a.reshape(3, 2)

weights = Tensor([
    [10, 20],
    [30, 40],
    [50, 60]
])

loss = (b * weights).sum()
loss.backward()

print("Original:")
print(a.data)

print("Reshaped:")
print(b.data)

print("Flattened:")
print(a.reshape(-1).data)

print("Loss:", loss.data)

print("B gradients:")
print(b.grad)

print("A gradients:")
print(a.grad)