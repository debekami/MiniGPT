from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("Sum:", a.sum().data)

print("Axis 0:", a.sum(axis=0).data)
print("Axis 1:", a.sum(axis=1).data)
print("Axis -1:", a.sum(axis=-1).data)

print("Axis 0 with keepdims:")
print(a.sum(axis=0, keepdims=True).data)

print("Axis 1 with keepdims:")
print(a.sum(axis=1, keepdims=True).data)