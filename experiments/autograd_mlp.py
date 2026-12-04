from minigpt.autograd.mlp import MLP

model = MLP(2, [3, 3, 1])

# Ustawiamy wszystkie parametry na 1.0
for parameter in model.parameters():
    parameter.data = 1.0

outputs = model.forward([1.0, 2.0])

outputs[0].backward()

print("Output:", outputs[0].data)
print("Layers count:", len(model.layers))
print("Parameters count:", len(model.parameters()))
print("First weight gradient:", model.parameters()[0].grad)