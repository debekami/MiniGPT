from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = Tensor([
    [1, 2],
    [3, 4],
    [5, 6]
])

c = a @ b

print("A shape:", a.data.shape)
print("B shape:", b.data.shape)

print("Output:")
print(c.data)

print("Output shape:", c.data.shape)
print("Parents correct:", c.parents == (a, b))
print("Operation:", c.op)