import numpy as np

from minigpt.autograd.tensor import Tensor


class Linear:
    def __init__(self, input_size: int, output_size: int):
        limit = np.sqrt(6/(input_size + output_size))
        self.weights = Tensor(
            np.random.uniform(
                -limit,
                limit,
                size=(input_size, output_size)
            ).astype(np.float32)
        )
        self.bias = Tensor(
            np.zeros(output_size, dtype=np.float32)
        )
        
    def forward(self, inputs: Tensor):
        return inputs.linear(self.weights, self.bias)
    
    def parameters(self):
        return [self.weights, self.bias]
    
    def __call__(self, inputs):
        return self.forward(inputs)
    

class Embedding:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int
    ):
        self.weights = Tensor(
            (np.random.randn(vocab_size, embedding_dim) * 0.02).astype(np.float32)
        )

    def forward(self, indices):
        return self.weights.gather(indices)

    def parameters(self):
        return [self.weights]

    def __call__(self, indices):
        return self.forward(indices)
    
class LayerNorm:
    def __init__(
        self,
        embedding_dim: int,
        eps: float = 1e-5
    ):
        self.gamma = Tensor(np.ones(embedding_dim, dtype=np.float32))
        self.beta = Tensor(np.zeros(embedding_dim, dtype=np.float32))
        self.eps = eps

    def forward(self, inputs: Tensor):
        return inputs.layer_norm(self.gamma, self.beta, self.eps)

    def parameters(self):
        return [self.gamma, self.beta]

    def __call__(self, inputs):
        return self.forward(inputs)


class RMSNorm:
    def __init__(self, embedding_dim: int, eps: float = 1e-5):
        self.gamma = Tensor(np.ones(embedding_dim, dtype=np.float32))
        self.eps = eps

    def forward(self, inputs: Tensor):
        return inputs.rms_norm(self.gamma, self.eps)

    def parameters(self):
        return [self.gamma]

    def __call__(self, inputs):
        return self.forward(inputs)
