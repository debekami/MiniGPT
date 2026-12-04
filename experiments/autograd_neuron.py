from minigpt.autograd.neuron import Neuron

neuron = Neuron(3)

# Ustawiamy konkretne wagi na potrzeby testu
neuron.weights[0].data = 2.0
neuron.weights[1].data = 3.0
neuron.weights[2].data = 4.0
neuron.bias.data = 1.0

inputs = [1.0, 2.0, 3.0]

output = neuron.forward(inputs)

output.backward()

print("Output:", output.data)

for weight in neuron.weights:
    print("Weight gradient:", weight.grad)

print("Bias gradient:", neuron.bias.grad)
print("Parameters count:", len(neuron.parameters()))

from minigpt.autograd.value import Value

for parameter in neuron.parameters():
    print(
        isinstance(parameter, Value),
        parameter.data,
        parameter.grad
    )