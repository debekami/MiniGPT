import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_mlp import MLP
from minigpt.autograd.tensor_losses import cross_entropy

np.random.seed(42)

model = MLP(3, [4, 4, 2])

x = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

targets = Tensor([
    [1, 0],
    [0, 1]
])

output = model(x)

print("Number of layers:", len(model.layers))
print("Output shape:", output.data.shape)

print("\nLogits:")
print(output.data)

print("\nProbabilities:")
print(output.softmax().data)

loss = cross_entropy(output, targets)
loss.backward()

print("\nLoss:", loss.data)

parameters = model.parameters()

print("\nParameter tensors:", len(parameters))
print("Total parameters:", sum(
    p.data.size for p in parameters
))

print("\nParameter gradients:")

for i, parameter in enumerate(parameters):
    print(
        f"Parameter {i}:",
        "Shape:", parameter.data.shape,
        "| Gradient norm:",
        np.linalg.norm(parameter.grad)
    )

print("\nAll gradients finite:", all(
    np.isfinite(p.grad).all()
    for p in parameters
))