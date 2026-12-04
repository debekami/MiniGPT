import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Linear

np.random.seed(42)

layer = Linear(3, 2)

print("Weights shape:", layer.weights.data.shape)
print("Bias shape:", layer.bias.data.shape)

layer.weights.data[:] = [
    [1, 2],
    [3, 4],
    [5, 6]
]

layer.bias.data[:] = [1, -1]

x = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

output = layer(x)

loss = output.sum()
loss.backward()

print("\nOutput:")
print(output.data)

print("\nLoss:", loss.data)

print("\nWeight gradients:")
print(layer.weights.grad)

print("\nBias gradients:")
print(layer.bias.grad)

print("\nInput gradients:")
print(x.grad)

parameters = layer.parameters()

print("\nParameter tensors:", len(parameters))

print(
    "Total parameters:",
    sum(p.data.size for p in parameters)
)