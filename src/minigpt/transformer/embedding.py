from minigpt.autograd.xp import get_xp
from minigpt.autograd.tensor_layers import Embedding

xp = get_xp()


class GPTEmbedding:
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embedding_dim: int
    ):
        self.token_embedding = Embedding(vocab_size, embedding_dim)
        self.position_embedding = Embedding(context_length, embedding_dim)
        self.context_length = context_length
        self._position_indices = {}

    def forward(self, indices):
        sequence_length = indices.shape[-1]
        
        if sequence_length > self.context_length:
            raise ValueError("Context length exceeded")
        
        token_embedding = self.token_embedding(indices)
        
        pos = self._position_indices.get(sequence_length)
        if pos is None:
            pos = xp.arange(sequence_length, dtype=xp.int64)
            self._position_indices[sequence_length] = pos
        position_embedding = self.position_embedding(pos)
        
        return token_embedding + position_embedding

    def parameters(self):
        return (
            self.token_embedding.parameters() 
            + self.position_embedding.parameters()
        )

    def __call__(self, indices):
        return self.forward(indices)
