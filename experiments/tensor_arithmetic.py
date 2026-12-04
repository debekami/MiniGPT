from minigpt.autograd.tensor import Tensor

a = Tensor([1, 2, 3])

print("Power:", (a ** 2).data)
print("Negation:", (-a).data)
print("Subtraction:", (a - 2).data)
print("Reverse subtraction:", (10 - a).data)
print("Division:", (a / 2).data)
print("Reverse division:", (6 / a).data)

b = a ** 2
b.backward()

print("Power gradients:", a.grad)

c = 6 / a
c.backward()

print("Division gradients:", a.grad)