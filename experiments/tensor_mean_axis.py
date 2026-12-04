from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("Mean:", a.mean().data)
print("Axis 0:", a.mean(axis=0).data)
print("Axis 1:", a.mean(axis=1).data)
print("Axis -1:", a.mean(axis=-1).data)

print("Keepdims:")
print(a.mean(axis=1, keepdims=True).data)

b = a.mean(axis=1)
weights = Tensor([3, 6])

c = (b * weights).sum()
c.backward()

print("Output:", c.data)

print("A gradients:")
print(a.grad)

print("Weights gradients:")
print(weights.grad)