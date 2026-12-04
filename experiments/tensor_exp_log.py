from minigpt.autograd.tensor import Tensor

a = Tensor([-1, 0, 1, 2])

b = a.exp()
b.sum().backward()

print("Exp:")
print(b.data)

print("Exp gradients:")
print(a.grad)


c = Tensor([0.5, 1, 2, 4])

d = c.log()
d.sum().backward()

print("\nLog:")
print(d.data)

print("Log gradients:")
print(c.grad)


e = a.exp().log()
e.sum().backward()

print("\nExp + Log:")
print(e.data)

print("Gradients:")
print(a.grad)