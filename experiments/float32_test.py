import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_optim import AdamW
from minigpt.serialization.checkpoint import load_checkpoint

tensor = Tensor([1.0, 2.0, 3.0])

loss = (tensor ** 2).mean()
loss.backward()

print("Tensor dtype:", tensor.data.dtype)
print("Gradient dtype:", tensor.grad.dtype)
print("Loss dtype:", loss.data.dtype)
print("Gradient:", tensor.grad)

model, tokenizer = load_checkpoint(
    "checkpoints/minigpt-corpus-v1"
)

parameters = model.parameters()

optimizer = AdamW(parameters)

print("\nAll parameters float32:", all(
    p.data.dtype == np.float32
    for p in parameters
))

print("All gradients float32:", all(
    p.grad.dtype == np.float32
    for p in parameters
))

print("AdamW moments float32:", all(
    m.dtype == np.float32
    for m in optimizer.m + optimizer.v
))

memory = sum(
    p.data.nbytes
    for p in parameters
)

print("\nParameter memory:", memory, "bytes")
print("Parameter memory:", memory / 1024, "KiB")

inputs = np.array([
    tokenizer.encode("w początkach")
])

logits = model(inputs)

print("\nLogits dtype:", logits.data.dtype)
print("All logits finite:", np.isfinite(logits.data).all())