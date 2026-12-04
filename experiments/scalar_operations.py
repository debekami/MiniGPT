from minigpt.autograd.value import Value

a = Value(2.0)

print((a + 5).data)
print((5 + a).data)
print((a * 3).data)
print((3 * a).data)
print((a * 2.5).data)

x = Value(2.0)

y = 3 * x + 5

y.backward()

print("y data:", y.data)
print("x grad:", x.grad)

a = Value(5.0)
b = Value(3.0)

print((-a).data)
print((a - b).data)
print((a - 2).data)
print((10 - a).data)
print((b - a).data)

x = Value(5.0)
y = Value(3.0)

z = x - y

z.backward()

print("z data:", z.data)
print("x grad:", x.grad)
print("y grad:", y.grad)

a = Value(10.0)
b = Value(2.0)

print((a / b).data)
print((a / 2).data)
print((20 / a).data)
print((b / a).data)

x = Value(10.0)
y = Value(2.0)

z = x / y

z.backward()

print("z data:", z.data)
print("x grad:", x.grad)
print("y grad:", y.grad)