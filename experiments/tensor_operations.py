from minigpt.autograd.tensor import Tensor

a = Tensor([[1, 2], [3, 4]])
b = Tensor([[5, 6], [7, 8]])

c = a + b
d = a * b
e = 2 * a + 1

print("Addition:")
print(c.data)

print("Multiplication:")
print(d.data)

print("Scalar operations:")
print(e.data)

print("Parents correct:", c.parents == (a, b))
print("Operation:", c.op)