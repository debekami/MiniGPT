import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.transformer.attention import (
    CausalSelfAttention
)

np.random.seed(42)

attention = CausalSelfAttention(
    embedding_dim=4
)

x = Tensor(
    np.random.randn(2, 3, 4)
)

output = attention(x)

print("Input shape:", x.data.shape)
print("Output shape:", output.data.shape)

print("\nOutput:")
print(output.data)

loss = (output ** 2).mean()
loss.backward()

parameters = attention.parameters()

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

print("\nAll gradients finite:", all(
    np.isfinite(p.grad).all()
    for p in [x, *parameters]
))

print("All parameter gradients nonzero:", all(
    np.linalg.norm(p.grad) > 1e-10
    for p in parameters
))

# Sprawdzenie causal mask

modified_data = x.data.copy()
modified_data[:, 2, :] += 100

modified_output = attention(
    Tensor(modified_data)
)

print("\nCausality preserved:", np.allclose(
    output.data[:, :2, :],
    modified_output.data[:, :2, :]
))