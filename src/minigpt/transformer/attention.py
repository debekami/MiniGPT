import numpy as np

from minigpt.autograd.xp import get_xp
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Linear

_CAUSAL_MASKS = {}


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    causal: bool = True
):
    head_dim = key.data.shape[-1]
    
    scores = query @ key.swapaxes(-1, -2)
    
    scores = scores / np.sqrt(head_dim)
    
    sequence_length = query.data.shape[-2]
    
    if causal:
        backend = get_xp()
        cache_key = (backend, sequence_length)
        mask = _CAUSAL_MASKS.get(cache_key)
        if mask is None:
            mask = backend.triu(
                backend.full(
                    (sequence_length, sequence_length),
                    -backend.inf,
                    dtype=backend.float32,
                ),
                k=1,
            )
            _CAUSAL_MASKS[cache_key] = mask
        
        scores += mask
        
    attention_weights = scores.softmax(axis=-1)
    
    output = attention_weights @ value
    
    return (output, attention_weights)

class CausalSelfAttention:
    def __init__(self, embedding_dim: int):
        self.query = Linear(embedding_dim, embedding_dim)
        self.key = Linear(embedding_dim, embedding_dim)
        self.value = Linear(embedding_dim, embedding_dim)
        self.projection = Linear(embedding_dim, embedding_dim)

    def forward(self, inputs: Tensor):
        query = self.query(inputs)
        key = self.key(inputs)
        value = self.value(inputs)
        
        output, attention_weights = scaled_dot_product_attention(
            query,
            key,
            value,
            causal=True
        )
        
        return self.projection(output)

    def parameters(self):
        return (self.query.parameters() + self.key.parameters() + self.value.parameters() + self.projection.parameters())

    def __call__(self, inputs):
        return self.forward(inputs)
    
class MultiHeadAttention:
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int
    ):
        if embedding_dim <= 0 or num_heads <= 0:
            raise ValueError("Dimensions must be positive")

        if embedding_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by num_heads"
            )
            
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        
        self.query = Linear(embedding_dim, embedding_dim)
        self.key = Linear(embedding_dim, embedding_dim)
        self.value = Linear(embedding_dim, embedding_dim)
        self.projection = Linear(embedding_dim, embedding_dim)

    def forward(self, inputs: Tensor):
        batch_size, sequence_length, _ = inputs.data.shape
        
        query = self.query(inputs)
        key = self.key(inputs)
        value = self.value(inputs)
        
        query = query.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).swapaxes(1, 2)
        
        key = key.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).swapaxes(1, 2)
        
        value = value.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).swapaxes(1, 2)
        
        output, attention_weights = scaled_dot_product_attention(
            query,
            key,
            value,
            causal=True
        )
        
        output = output.swapaxes(1, 2).reshape(
            batch_size,
            sequence_length,
            self.embedding_dim
        )
        
        return self.projection(output)

    def parameters(self):
        return (self.query.parameters() + self.key.parameters() + self.value.parameters() + self.projection.parameters())

    def __call__(self, inputs):
        return self.forward(inputs)
