from minigpt.autograd.tensor import Tensor

a = Tensor([
    [1, 2, 3],
    [4, 5, 6]
])

b = a.mean()
b.backward()

print("Mean:", b.data)
print("Gradients:")
print(a.grad)

c = (a ** 2).mean()
c.backward()

print("Squared mean:", c.data)
print("Gradients:")
print(a.grad)