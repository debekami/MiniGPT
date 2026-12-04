import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_optim import AdamW

parameter = Tensor([5.0, -3.0, 8.0])

optimizer = AdamW(
    [parameter],
    learning_rate=0.1,
    weight_decay=0.01
)

print("Initial parameters:")
print(parameter.data)

for step in range(200):
    optimizer.zero_grad()

    loss = (parameter ** 2).mean()

    loss.backward()

    optimizer.step()

    if step == 0 or (step + 1) % 20 == 0:
        print(
            f"Step {step + 1:3d} | "
            f"Loss: {loss.data:.8f}"
        )

print("\nFinal parameters:")
print(parameter.data)

print("\nFinal loss:")
print((parameter ** 2).mean().data)

print("\nOptimizer steps:", optimizer.t)

print("All parameters finite:",
    np.isfinite(parameter.data).all()
)

print("First moment shape:", optimizer.m[0].shape)
print("Second moment shape:", optimizer.v[0].shape)