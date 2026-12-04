import numpy as np
import time

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.grad_mode import (
    no_grad,
    is_grad_enabled
)
from minigpt.serialization.checkpoint import load_checkpoint


x = Tensor([1.0, 2.0, 3.0])

normal = (x ** 2).mean()

with no_grad():
    detached = (x ** 2).mean()

print("Normal parents:", len(normal.parents))
print("No grad parents:", len(detached.parents))

print("Results identical:", np.allclose(
    normal.data,
    detached.data
))

print("Grad mode restored:", is_grad_enabled())

normal.backward()

print("Backward still works:", np.allclose(
    x.grad,
    [2 / 3, 4 / 3, 2]
))

# Model benchmark

model, tokenizer = load_checkpoint(
    "checkpoints/minigpt-corpus-float32"
)

inputs = np.array([
    tokenizer.encode("w początkach")
])

iterations = 200

start = time.perf_counter()

for _ in range(iterations):
    normal_logits = model(inputs)

normal_time = time.perf_counter() - start

start = time.perf_counter()

with no_grad():
    for _ in range(iterations):
        detached_logits = model(inputs)

no_grad_time = time.perf_counter() - start

print("\nNormal time:", normal_time)
print("No grad time:", no_grad_time)
print("Speedup:", normal_time / no_grad_time)

print("\nLogits identical:", np.array_equal(
    normal_logits.data,
    detached_logits.data
))

print("Normal logits parents:", len(
    normal_logits.parents
))

print("Detached logits parents:", len(
    detached_logits.parents
))