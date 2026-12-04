import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import LayerNorm

layer = LayerNorm(4)

x = Tensor([
    [
        [2, 4, 6, 8],
        [10, 20, 30, 40]
    ],
    [
        [-4, -2, 2, 4],
        [1, 1, 1, 1]
    ]
])

output = layer(x)

print("Input shape:", x.data.shape)
print("Output shape:", output.data.shape)

print("\nOutput:")
print(output.data)

print("\nMeans:")
print(output.data.mean(axis=-1))

print("\nVariances:")
print(output.data.var(axis=-1))

weights = Tensor([1, 2, 3, 4])

loss = (output * weights).sum()
loss.backward()

print("\nGamma gradients:")
print(layer.gamma.grad)

print("\nBeta gradients:")
print(layer.beta.grad)

print("\nInput gradients:")
print(x.grad)

print("\nInput gradient shape:", x.grad.shape)

print("All gradients finite:", all(
    np.isfinite(p.grad).all()
    for p in [x, *layer.parameters()]
))

print("\nTotal parameters:", sum(
    p.data.size for p in layer.parameters()
))