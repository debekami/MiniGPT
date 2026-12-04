import numpy as np

from minigpt.transformer.embedding import GPTEmbedding

embedding = GPTEmbedding(
    vocab_size=4,
    context_length=3,
    embedding_dim=2
)

embedding.token_embedding.weights.data[:] = [
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8]
]

embedding.position_embedding.weights.data[:] = [
    [0.1, 0.2],
    [0.3, 0.4],
    [0.5, 0.6]
]

indices = np.array([
    [0, 1, 0],
    [2, 3, 1]
])

output = embedding(indices)

print("Input IDs:")
print(indices)

print("\nOutput:")
print(output.data)

print("Output shape:", output.data.shape)

loss = output.sum()
loss.backward()

print("\nLoss:", loss.data)

print("\nToken embedding gradients:")
print(embedding.token_embedding.weights.grad)

print("\nPosition embedding gradients:")
print(embedding.position_embedding.weights.grad)

print("\nTotal parameters:", sum(
    p.data.size for p in embedding.parameters()
))