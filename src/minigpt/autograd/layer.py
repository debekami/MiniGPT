from minigpt.autograd.neuron import Neuron


class Layer:
    def __init__(self, input_size: int, output_size: int):
        self.neurons = [
            Neuron(input_size)
            for _ in range(output_size)
        ]

    def forward(self, inputs):
        outputs = []
        
        for neuron in self.neurons:
            outputs.append(neuron.forward(inputs))
            
        return outputs

    def parameters(self):
        parameters = []
        
        for neuron in self.neurons:
            parameters.extend(neuron.parameters())
            
        return parameters