from minigpt.autograd.value import Value

a = Value(2.0)
b = Value(3.0)

c = a + b
d = a * b

print("a local gradients:", a.local_gradients())
print("c local gradients:", c.local_gradients())
print("d local gradients:", d.local_gradients())