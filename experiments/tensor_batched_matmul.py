from minigpt.autograd.tensor import Tensor

a = Tensor([
    [
        [1, 2],
        [3, 4]
    ],
    [
        [5, 6],
        [7, 8]
    ]
])

b = Tensor([
    [1, 2],
    [3, 4]
])

c = a @ b

loss = c.sum()
loss.backward()

print("A shape:", a.data.shape)
print("B shape:", b.data.shape)

print("\nOutput:")
print(c.data)

print("Output shape:", c.data.shape)

print("\nLoss:", loss.data)

print("\nA gradients:")
print(a.grad)

print("\nB gradients:")
print(b.grad)

print("\nA gradient shape:", a.grad.shape)
print("B gradient shape:", b.grad.shape)