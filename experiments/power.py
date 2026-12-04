from minigpt.autograd.value import Value

x = Value(2.0)

y = x ** 3
y.backward()

print("y data:", y.data)
print("x grad:", x.grad)

x = Value(3.0)

y = (2 * x + 1) ** 2
y.backward()

print("y data:", y.data)
print("x grad:", x.grad)