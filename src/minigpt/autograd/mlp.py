from minigpt.autograd.layer import Layer


class MLP:
    def __init__(self, input_size: int, layer_sizes: list):
        sizes = [input_size] + layer_sizes

        self.layers = []
        
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            self.layers.append(Layer(n_in, n_out))

    def forward(self, inputs):
        for i, layer in enumerate(self.layers):
            inputs = layer.forward(inputs)
            
            if i != len(self.layers) - 1:
                inputs = [output.relu() for output in inputs]
                
        return inputs

    def parameters(self):
        parameters = []
        
        for layer in self.layers:
            parameters.extend(layer.parameters())
            
        return parameters