import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.transformer.block import TransformerBlock

np.random.seed(42)

block = TransformerBlock(
    embedding_dim=8,
    num_heads=2,
    expansion_factor=4
)

x = Tensor(
    np.random.randn(2, 3, 8)
)

output = block(x)

print("Input shape:", x.data.shape)
print("Output shape:", output.data.shape)

print("\nOutput:")
print(output.data)

loss = (output ** 2).mean()
loss.backward()

parameters = block.parameters()

print("\nLoss:", loss.data)

print("Parameter tensors:", len(parameters))

print("Total parameters:", sum(
    p.data.size for p in parameters
))

print("\nGradient norms:")

for i, parameter in enumerate(parameters):
    print(
        f"Parameter {i}:",
        np.linalg.norm(parameter.grad)
    )

print("\nInput gradient norm:", np.linalg.norm(x.grad))

print("All gradients finite:", all(
    np.isfinite(p.grad).all()
    for p in [x, *parameters]
))

# Causality test

modified_data = x.data.copy()
modified_data[:, 2, :] += 100

modified_output = block(Tensor(modified_data))

print("Causality preserved:", np.allclose(
    output.data[:, :2, :],
    modified_output.data[:, :2, :]
))

# Residual connection test

for parameter in parameters:
    parameter.data.fill(0)

residual_output = block(x)

print("Residual connection correct:", np.allclose(
    residual_output.data,
    x.data
))