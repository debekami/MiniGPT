import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Embedding

embedding = Embedding(4, 2)

embedding.weights.data[:] = [
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8]
]

indices = np.array([
    [1, 2],
    [1, 3]
])

output = embedding(indices)

print("Embedding weights:")
print(embedding.weights.data)

print("\nOutput:")
print(output.data)

print("Output shape:", output.data.shape)

loss = output.sum()
loss.backward()

print("\nLoss:", loss.data)

print("\nWeight gradients:")
print(embedding.weights.grad)

print("\nTotal parameters:", sum(
    p.data.size for p in embedding.parameters()
))