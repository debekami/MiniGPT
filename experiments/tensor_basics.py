from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2],
    [3, 4]
])

print("Data:")
print(a.data)

print("Gradients:")
print(a.grad)

print("Shape:", a.data.shape)
print("Dimensions:", a.data.ndim)
print("Data type:", a.data.dtype)
print("Parents:", a.parents)