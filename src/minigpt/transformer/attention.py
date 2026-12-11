import numpy as np

from minigpt.autograd.grad_mode import is_grad_enabled
from minigpt.autograd.xp import device_id, get_xp
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Linear
from minigpt.transformer.rope import rope_tables

_CAUSAL_MASKS = {}


def causal_mask(sequence_length: int):
    backend = get_xp()
    cache_key = (backend, device_id(), sequence_length)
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
    return mask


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
        scores += causal_mask(sequence_length)
        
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
        num_heads: int,
        rope: bool = False,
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
        if rope and self.head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")
        self.rope = rope
        
        self.query = Linear(embedding_dim, embedding_dim)
        self.key = Linear(embedding_dim, embedding_dim)
        self.value = Linear(embedding_dim, embedding_dim)
        self.projection = Linear(embedding_dim, embedding_dim)

    def forward(self, inputs: Tensor, cache=None):
        query = self.query(inputs)
        key = self.key(inputs)
        value = self.value(inputs)
        
        length = inputs.data.shape[1]
        if self.rope:
            # Rotated before they enter the cache: a cached key keeps the
            # angle of its own position.
            start = 0 if cache is None else cache.position
            cos, sin = rope_tables(self.head_dim, start, length, query.data.dtype)
            query = query.rope(cos, sin, self.num_heads)
            key = key.rope(cos, sin, self.num_heads)
        if cache is None:
            mask = causal_mask(length)
        else:
            if is_grad_enabled():
                raise RuntimeError("KV cache works only under no_grad()")
            past = cache.length
            keys, values = cache.append(key.data, value.data)
            key, value = Tensor(keys), Tensor(values)
            # A single new token may look at everything, so it needs no mask.
            mask = causal_mask(past + length)[past:] if length > 1 else None

        output = query.attention(key, value, self.num_heads, mask=mask)
        
        return self.projection(output)

    def parameters(self):
        return (self.query.parameters() + self.key.parameters() + self.value.parameters() + self.projection.parameters())

    def __call__(self, inputs, cache=None):
        return self.forward(inputs, cache)
