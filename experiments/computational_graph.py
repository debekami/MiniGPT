from minigpt.autograd.value import Value

a = Value(2.0)
b = Value(3.0)
c = Value(4.0)

d = a * b
e = d + c


visited = set()
topo = []

def build_topo(node):
    if node in visited:
        return

    visited.add(node)

    for parent in node.parents:
        build_topo(parent)
        
    topo.append(node)

def traverse(node):
    if node in visited:
        return
    else:
        visited.add(node)

    print("Data:", node.data, "| Operation:", node.op)

    for parent in node.parents:
        traverse(parent)


a = Value(2.0)
b = Value(3.0)

c = a * b
d = c + a

traverse(d)

print("Visited nodes:", len(visited))

a = Value(2.0)
b = Value(3.0)

c = a * b
d = c + a

build_topo(d)

print("Topological order:")

for node in topo:
    print(node.data)
    
print("Backward order:")

for node in reversed(topo):
    print(node.data)