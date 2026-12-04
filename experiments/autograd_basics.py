from minigpt.autograd.value import Value

a = Value(2.0)
b = Value(3.0)

print("a data:", a.data)
print("a grad:", a.grad)

print("b data:", b.data)
print("b grad:", b.grad)

c = a + b

print("c data:", c.data)
print("c grad:", c.grad)
print("c type:", type(c).__name__)

d = a * b

print("d data:", d.data)
print("d grad:", d.grad)
print("d type:", type(d).__name__)

e = (a + b) * b

print("e data:", e.data)
print("e grad:", e.grad)

a = Value(2.0)
b = Value(3.0)

c = a + b
d = a * b

print("a parents:", a.parents)
print("b parents:", b.parents)

for parent in c.parents:
    print("c parent:", parent.data)

for parent in d.parents:
    print("d parent:", parent.data)
    
print(c.parents[0] is a)
print(c.parents[1] is b)

e = (a + b) * b

print("a operation:", a.op)
print("c operation:", c.op)
print("d operation:", d.op)

print("e data:", e.data)
print("e operation:", e.op)
print("e first parent operation:", e.parents[0].op)