import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_losses import (
    cross_entropy,
    sparse_cross_entropy
)

np.random.seed(42)

data = np.random.randn(2, 4, 10)

targets = np.random.randint(
    0, 10, size=(2, 4)
)

# Standard Cross Entropy

logits1 = Tensor(data)

one_hot = Tensor(
    np.eye(10, dtype=np.float32)[targets]
)

loss1 = cross_entropy(logits1, one_hot)
loss1.backward()

# Sparse Cross Entropy

logits2 = Tensor(data)

loss2 = sparse_cross_entropy(logits2, targets)
loss2.backward()

print("Standard loss:", loss1.data)
print("Sparse loss:", loss2.data)

print("\nLoss identical:", np.allclose(
    loss1.data, loss2.data
))

print("Gradients identical:", np.allclose(
    logits1.grad,
    logits2.grad,
    atol=1e-6
))

print("Maximum gradient difference:", np.max(
    np.abs(logits1.grad - logits2.grad)
))

print("\nOne-hot memory:", one_hot.data.nbytes)
print("Sparse targets memory:", targets.nbytes)