from minigpt.autograd.tensor import Tensor

a = Tensor([[1, 2], [3, 4]])
b = Tensor([[5, 6], [7, 8]])

c = a * b
d = c + a

d.backward()

print("Output:")
print(d.data)

print("A gradients:")
print(a.grad)

print("B gradients:")
print(b.grad)

print("C gradients:")
print(c.grad)

print("D gradients:")
print(d.grad)