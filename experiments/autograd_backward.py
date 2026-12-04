from minigpt.autograd.value import Value

a = Value(2.0)
b = Value(3.0)

c = a * b
d = c + a

d.backward()

print("a grad:", a.grad)
print("b grad:", b.grad)
print("c grad:", c.grad)
print("d grad:", d.grad)

x = Value(2.0)
y = Value(3.0)

z = (x * y + x) * y

z.backward()

print("z data:", z.data)
print("x grad:", x.grad)
print("y grad:", y.grad)