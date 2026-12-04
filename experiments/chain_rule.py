from minigpt.autograd.value import Value

a = Value(2.0)
b = Value(3.0)
c = Value(4.0)

d = a * b
e = d * c

e.grad = 1.0


def propagate(node):
    for parent, local_gradient in zip(node.parents, node.local_gradients()):
        parent.grad = node.grad * local_gradient


propagate(e)
propagate(d)

print("a grad:", a.grad)
print("b grad:", b.grad)
print("c grad:", c.grad)
print("d grad:", d.grad)
print("e grad:", e.grad)