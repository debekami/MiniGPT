from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Linear


class FeedForward:
    def __init__(
        self,
        embedding_dim: int,
        expansion_factor: int = 4
    ):
        hidden_dim = embedding_dim * expansion_factor
        
        self.fc1 = Linear(embedding_dim, hidden_dim)
        self.fc2 = Linear(hidden_dim, embedding_dim)

    def forward(self, inputs: Tensor):
        output = self.fc1(inputs)
        output = output.gelu()
        
        output = self.fc2(output)
        
        return output

    def parameters(self):
        return (self.fc1.parameters() + self.fc2.parameters())

    def __call__(self, inputs):
        return self.forward(inputs)