import numpy as np

from minigpt.autograd.tensor import Tensor

a = Tensor(
    np.arange(1, 25).reshape(2, 3, 4)
)

b = a.swapaxes(1, 2)

print("Original shape:", a.data.shape)
print("Swapped shape:", b.data.shape)

print("\nSwapped first batch:")
print(b.data[0])

c = a.permute(2, 0, 1)

print("\nPermuted shape:", c.data.shape)

restored = c.permute(1, 2, 0)

print("Restored shape:", restored.data.shape)

print("Restored correct:", np.array_equal(
    restored.data,
    a.data
))

weights = Tensor(
    np.arange(1, 25).reshape(4, 2, 3)
)

loss = (c * weights).sum()
loss.backward()

print("\nGradient shape:", a.grad.shape)

print("A gradients:")
print(a.grad)

expected = np.transpose(
    weights.data,
    (1, 2, 0)
)

print("\nPermute backward correct:", np.allclose(
    a.grad,
    expected
))

# Test swapaxes backward

loss = (b ** 2).sum()
loss.backward()

print("Swapaxes backward correct:", np.allclose(
    a.grad,
    2 * a.data
))