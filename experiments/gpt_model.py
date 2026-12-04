import numpy as np

from minigpt.models.gpt import GPT
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import cross_entropy

np.random.seed(42)

model = GPT(
    vocab_size=10,
    context_length=4,
    embedding_dim=8,
    num_heads=2,
    num_layers=2
)

indices = np.array([
    [4, 7, 9, 0],
    [7, 9, 0, 8]
])

targets = np.array([
    [7, 9, 0, 8],
    [9, 0, 8, 2]
])

logits = model(indices)

print("Input shape:", indices.shape)
print("Logits shape:", logits.data.shape)

probabilities = logits.softmax(axis=-1)

print("\nProbability sums:")
print(probabilities.data.sum(axis=-1))

# Nasza Cross Entropy przyjmuje One-Hot targets

targets_one_hot = Tensor(
    np.eye(model.vocab_size)[targets]
)

loss = cross_entropy(
    logits,
    targets_one_hot
)

loss.backward()

parameters = model.parameters()

print("\nLoss:", loss.data)

print("Parameter tensors:", len(parameters))

print("Total parameters:", sum(
    p.data.size for p in parameters
))

print("All gradients finite:", all(
    np.isfinite(p.grad).all()
    for p in parameters
))

print("\nToken embedding gradient norm:",
    np.linalg.norm(
        model.embedding.token_embedding.weights.grad
    )
)

print("First block query gradient norm:",
    np.linalg.norm(
        model.blocks[0].attention.query.weights.grad
    )
)

print("LM Head gradient norm:",
    np.linalg.norm(
        model.lm_head.weights.grad
    )
)

predictions = np.argmax(
    probabilities.data,
    axis=-1
)

print("\nPredictions:")
print(predictions)

# Causality test

modified_indices = indices.copy()
modified_indices[:, -1] = 5

modified_logits = model(modified_indices)

print("\nCausality preserved:", np.allclose(
    logits.data[:, :-1, :],
    modified_logits.data[:, :-1, :]
))