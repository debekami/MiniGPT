from minigpt.autograd.tensor import Tensor

a = Tensor([-2, -1, 0, 1, 2])

b = a.relu()
b.sum().backward()

print("ReLU:")
print(b.data)
print("Gradients:")
print(a.grad)

c = a.tanh()
c.sum().backward()

print("\nTanh:")
print(c.data)
print("Gradients:")
print(a.grad)

d = a.gelu()
d.sum().backward()

print("\nGELU:")
print(d.data)
print("Gradients:")
print(a.grad)