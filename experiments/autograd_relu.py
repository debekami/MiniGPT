from minigpt.autograd.value import Value

for number in [-3.0, 0.0, 3.0]:
    x = Value(number)

    y = x.relu()
    y.backward()

    print("x data:", x.data)
    print("y data:", y.data)
    print("x grad:", x.grad)
    print()
    
x = Value(2.0)

y = (3 * x - 2).relu() ** 2

y.backward()

print("y data:", y.data)
print("x grad:", x.grad)