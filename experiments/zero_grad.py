from minigpt.autograd.value import Value

a = Value(2.0)
b = Value(3.0)

c = a * b
d = c + a

d.backward()

print("First backward:", a.grad, b.grad)

d.backward()

print("Second backward:", a.grad, b.grad)