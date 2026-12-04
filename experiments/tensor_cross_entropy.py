from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import cross_entropy

logits = Tensor([
    [2, 1, 0],
    [0, 3, 1]
])

targets = Tensor([
    [1, 0, 0],
    [0, 1, 0]
])

loss = cross_entropy(logits, targets)

loss.backward()

print("Probabilities:")
print(logits.softmax().data)

print("\nLog probabilities:")
print(logits.log_softmax().data)

print("\nLoss:", loss.data)

print("\nGradients:")
print(logits.grad)

print("\nStable Cross Entropy:")

extreme_logits = Tensor([[1000, 0]])
extreme_targets = Tensor([[0, 1]])

extreme_loss = cross_entropy(
    extreme_logits,
    extreme_targets
)

extreme_loss.backward()

print("Loss:", extreme_loss.data)
print("Gradients:", extreme_logits.grad)