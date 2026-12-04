import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.transformer.attention import (
    MultiHeadAttention
)

np.random.seed(42)

attention = MultiHeadAttention(
    embedding_dim=8,
    num_heads=2
)

x = Tensor(
    np.random.randn(2, 3, 8)
)

output = attention(x)

print("Input shape:", x.data.shape)
print("Output shape:", output.data.shape)

print("Number of heads:", attention.num_heads)
print("Head dimension:", attention.head_dim)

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

# Sprawdzenie causal mask

modified_data = x.data.copy()
modified_data[:, 2, :] += 100

modified_output = attention(
    Tensor(modified_data)
)

print("Causality preserved:", np.allclose(
    output.data[:, :2, :],
    modified_output.data[:, :2, :]
))

# Walidacja nieprawidłowej konfiguracji

try:
    MultiHeadAttention(
        embedding_dim=8,
        num_heads=3
    )
except ValueError:
    print("Invalid configuration rejected: True")
else:
    print("Invalid configuration rejected: False")