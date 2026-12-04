import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_mlp import MLP
from minigpt.autograd.tensor_losses import cross_entropy
from minigpt.autograd.tensor_optim import SGD

np.random.seed(42)

x = Tensor([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
])

targets = Tensor([
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 0]
])

model = MLP(3, [8, 3])

optimizer = SGD(
    model.parameters(),
    learning_rate=0.1
)

print("Before training:")
print(model(x).softmax().data)

for epoch in range(500):
    optimizer.zero_grad()

    logits = model(x)
    loss = cross_entropy(logits, targets)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch: {epoch + 1} | "
            f"Loss: {loss.data:.6f}"
        )

probabilities = model(x).softmax()

print("\nAfter training:")
print(probabilities.data)

print("\nPredicted classes:")
print(np.argmax(probabilities.data, axis=-1))

print("\nExpected classes:")
print(np.argmax(targets.data, axis=-1))

from minigpt.autograd.tensor_generation import generate

vocabulary = ["Kot", "pije", "mleko"]

generated = generate(
    model,
    start_token=0,
    vocab_size=len(vocabulary),
    max_new_tokens=11
)

text = " ".join(
    vocabulary[token_id]
    for token_id in generated
)

print("\nGenerated token IDs:")
print(generated)

print("\nGenerated text:")
print(text)