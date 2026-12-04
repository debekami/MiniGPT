from minigpt.autograd.layer import Layer

layer = Layer(2, 2)

layer.neurons[0].weights[0].data = 2.0
layer.neurons[0].weights[1].data = 3.0
layer.neurons[0].bias.data = 1.0

layer.neurons[1].weights[0].data = 4.0
layer.neurons[1].weights[1].data = 5.0
layer.neurons[1].bias.data = 2.0

outputs = layer.forward([1.0, 2.0])

for output in outputs:
    print("Output:", output.data)

print("Parameters count:", len(layer.parameters()))

result = outputs[0] + outputs[1]
result.backward()

for parameter in layer.parameters():
    print("Gradient:", parameter.grad)