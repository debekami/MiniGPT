class Sequential:
    def __init__(self, layers: list):
        self.layers = layers
        
    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer.forward(inputs)
            
        return inputs
    
    def backward(self, gradient):
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
            
        return gradient
    
    def parameters(self):
        parameters = []
        
        for layer in self.layers:
            parameter = layer.parameters()
            
            parameters.extend(parameter)
            
        return parameters