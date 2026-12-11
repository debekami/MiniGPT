from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import LayerNorm, RMSNorm
from minigpt.transformer.attention import MultiHeadAttention
from minigpt.transformer.feed_forward import FeedForward

NORMS = ("layernorm", "rmsnorm")


def make_norm(kind: str, embedding_dim: int):
    if kind == "layernorm":
        return LayerNorm(embedding_dim)
    if kind == "rmsnorm":
        return RMSNorm(embedding_dim)
    raise ValueError(f"norm must be one of {NORMS}, got {kind!r}")


class TransformerBlock:
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
        rope: bool = False,
        norm: str = "layernorm",
        feed_forward: str = "gelu",
    ):
        self.norm1 = make_norm(norm, embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim, num_heads, rope=rope)
        self.norm2 = make_norm(norm, embedding_dim)
        self.feed_forward = FeedForward(
            embedding_dim, expansion_factor, activation=feed_forward
        )
        self.dropout = dropout
        self.training = True

    def forward(self, inputs: Tensor, cache=None):
        x = inputs + self.attention(self.norm1(inputs), cache).dropout(self.dropout, training=self.training)
        x = x + self.feed_forward(self.norm2(x)).dropout(self.dropout, training=self.training)

        return x

    def parameters(self):
        return (
            self.norm1.parameters() +
            self.attention.parameters() +
            self.norm2.parameters() +
            self.feed_forward.parameters()
        )

    def __call__(self, inputs, cache=None):
        return self.forward(inputs, cache)