def f(x):
    return x ** 2

x = -0.0
h = 0.00001

derivative = (f(x + h) - f(x)) / h

print(derivative)