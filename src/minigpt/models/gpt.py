from minigpt.autograd.tensor_layers import Linear, LayerNorm

from minigpt.transformer.embedding import GPTEmbedding
from minigpt.transformer.block import TransformerBlock


class GPT:
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        num_heads: int,
        num_layers: int,
        expansion_factor: int = 4,
        dropout: float = 0.0
    ):
        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout probability must be in [0, 1)")

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.expansion_factor = expansion_factor
        self.dropout = dropout
        
        self.embedding = GPTEmbedding(vocab_size, context_length, embedding_dim)
        self.blocks = [
            TransformerBlock(
                embedding_dim,
                num_heads,
                expansion_factor,
                dropout
            )
            for _ in range(num_layers)
        ]

        self.set_training(True)
        
        self.norm = LayerNorm(embedding_dim)
        self.lm_head = Linear(embedding_dim, vocab_size)

    def forward(self, indices):
        x = self.embedding(indices)
        
        for block in self.blocks:
            x = block(x)
            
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

    def __call__(self, indices):
        return self.forward(indices)

    def set_training(self, mode: bool):
        for block in self.blocks:
            block.training = mode
