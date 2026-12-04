from minigpt.autograd.value import Value

a = Value(2.0)
b = Value(3.0)

c = a * b
d = c + a

d.grad = 1.0


def propagate(node):
    for parent, local_gradient in zip(node.parents, node.local_gradients()):
        parent.grad += node.grad * local_gradient


propagate(d)
propagate(c)

print("a grad:", a.grad)
print("b grad:", b.grad)
print("c grad:", c.grad)
print("d grad:", d.grad)

x = Value(5.0)
y = x * x

y.grad = 1.0

propagate(y)

print("x grad:", x.grad)