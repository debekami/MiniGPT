
class SGD:
    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate
        
    def step(self, parameter, gradient):
        return parameter - self.learning_rate * gradient
    
    def step_model(self, model):
        for parameter, gradient in model.parameters():
            parameter -= self.learning_rate * gradient