import numpy as np

from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Linear

from minigpt.transformer.embedding import GPTEmbedding
from minigpt.transformer.block import NORMS, TransformerBlock, make_norm
from minigpt.transformer.feed_forward import FEED_FORWARDS
from minigpt.transformer.kv_cache import KVCache

POSITIONAL_ENCODINGS = ("learned", "rope")


class TiedHead:
    """Output layer that reuses the token embedding matrix.

    logits = x @ embedding.T + bias. The same matrix turns tokens into
    vectors and vectors back into token scores, so a small model saves
    vocab_size x embedding_dim parameters and the embedding of a rare token
    also learns from every prediction of it.
    """

    def __init__(self, embedding, vocab_size: int):
        self.embedding = embedding
        self.bias = Tensor(np.zeros(vocab_size, dtype=np.float32))

    def __call__(self, inputs):
        return inputs.linear(self.embedding.weights.T, self.bias)

    def parameters(self):
        # The matrix itself is a parameter of the embedding.
        return [self.bias]


class GPT:
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        num_heads: int,
        num_layers: int,
        expansion_factor: int = 4,
        dropout: float = 0.0,
        tie_embeddings: bool = False,
        positional: str = "learned",
        norm: str = "layernorm",
        feed_forward: str = "gelu",
    ):
        """positional: "learned" (a position table, MiniGPTv1/v2) or "rope".
        norm: "layernorm" or "rmsnorm". feed_forward: "gelu" or "swiglu".
        The defaults are the architecture of MiniGPTv1/v2."""
        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout probability must be in [0, 1)")
        if positional not in POSITIONAL_ENCODINGS:
            raise ValueError(
                f"positional must be one of {POSITIONAL_ENCODINGS}, got {positional!r}"
            )

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.expansion_factor = expansion_factor
        self.dropout = dropout
        if norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
        if feed_forward not in FEED_FORWARDS:
            raise ValueError(
                f"feed_forward must be one of {FEED_FORWARDS}, got {feed_forward!r}"
            )
        self.tie_embeddings = bool(tie_embeddings)
        self.positional = positional
        self.norm_type = norm
        self.feed_forward = feed_forward
        rope = positional == "rope"
        
        self.embedding = GPTEmbedding(
            vocab_size, context_length, embedding_dim, learned_positions=not rope
        )
        self.blocks = [
            TransformerBlock(
                embedding_dim,
                num_heads,
                expansion_factor,
                dropout,
                rope=rope,
                norm=norm,
                feed_forward=feed_forward,
            )
            for _ in range(num_layers)
        ]

        self.set_training(True)
        self._scale_residual_projections()
        
        self.norm = make_norm(norm, embedding_dim)
        if self.tie_embeddings:
            self.lm_head = TiedHead(self.embedding.token_embedding, vocab_size)
        else:
            self.lm_head = Linear(embedding_dim, vocab_size)

    def _scale_residual_projections(self):
        """Shrink the layers that write into the residual stream.

        Every block adds the output of its attention projection and of fc2
        to the stream, so with 2 * num_layers additions the stream would
        grow with depth. Scaling those weights by 1 / sqrt(2 * num_layers)
        (GPT-2) keeps it about the same size at the start of training.
        """
        scale = (2 * len(self.blocks)) ** -0.5 if self.blocks else 1.0
        for block in self.blocks:
            block.attention.projection.weights.data *= scale
            block.feed_forward.fc2.weights.data *= scale

    def set_dropout(self, dropout: float):
        """Change dropout, e.g. none in pretraining and some in fine-tuning."""
        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout probability must be in [0, 1)")
        self.dropout = dropout
        for block in self.blocks:
            block.dropout = dropout

    def new_cache(self) -> KVCache:
        return KVCache(len(self.blocks), self.context_length)

    def forward(self, indices, cache: KVCache | None = None):
        """Return logits for every position.

        With a cache, ``indices`` holds only the tokens the cache has not seen
        yet and the result covers just the last position.
        """
        if cache is None:
            x = self.embedding(indices)

            for block in self.blocks:
                x = block(x)
        else:
            x = self.embedding(indices, cache.length)

            for block, layer_cache in zip(self.blocks, cache.layers):
                x = block(x, layer_cache)
            x = Tensor(x.data[:, -1:])
            
        norm = self.norm(x)
        logits = self.lm_head(norm)
        
        return logits
        

    def parameters(self):
        parameters = self.embedding.parameters()
        
        for block in self.blocks:
            parameters.extend(block.parameters())
            
        parameters.extend(self.norm.parameters())
        parameters.extend(self.lm_head.parameters())
        
        return parameters

    def weight_decay_mask(self):
        """Decay only Linear weights: no biases, LayerNorms or embeddings."""
        embeddings = {id(p) for p in self.embedding.parameters()}
        return [
            p.data.ndim >= 2 and id(p) not in embeddings
            for p in self.parameters()
        ]

    def __call__(self, indices, cache: KVCache | None = None):
        return self.forward(indices, cache)

    def set_training(self, mode: bool):
        for block in self.blocks:
            block.training = mode
        self.embedding.training = mode

    @property
    def neftune_alpha(self) -> float:
        return self.embedding.neftune_alpha

    def set_neftune(self, alpha: float):
        """NEFTune noise for fine-tuning; 0 turns it off. Never in eval."""
        if not alpha >= 0:
            raise ValueError("NEFTune alpha must be >= 0")
        self.embedding.neftune_alpha = float(alpha)
