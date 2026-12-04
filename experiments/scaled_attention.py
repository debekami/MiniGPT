import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.transformer.attention import (
    scaled_dot_product_attention
)

query = Tensor([
    [[1, 0], [0, 1]]
])

key = Tensor([
    [[1, 0], [0, 1]]
])

value = Tensor([
    [[2, 0], [0, 4]]
])

output, weights = scaled_dot_product_attention(
    query,
    key,
    value,
    causal=True
)

print("Query shape:", query.data.shape)
print("Key shape:", key.data.shape)
print("Value shape:", value.data.shape)

print("\nAttention weights:")
print(weights.data)

print("\nAttention weights sum:")
print(weights.data.sum(axis=-1))

print("\nOutput:")
print(output.data)

print("Output shape:", output.data.shape)

loss = output.sum()
loss.backward()

print("\nQuery gradients:")
print(query.grad)

print("\nKey gradients:")
print(key.grad)

print("\nValue gradients:")
print(value.grad)

print("\nAll gradients finite:", all(
    np.isfinite(t.grad).all()
    for t in [query, key, value]
))

print("Causal mask correct:", np.allclose(
    np.triu(weights.data, k=1),
    0
))