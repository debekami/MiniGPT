from minigpt.autograd.xp import device_id, get_xp
from minigpt.autograd.tensor_layers import Embedding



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

    def forward(self, indices, start: int = 0):
        sequence_length = indices.shape[-1]
        
        if start + sequence_length > self.context_length:
            raise ValueError("Context length exceeded")
        
        token_embedding = self.token_embedding(indices)
        
        backend = get_xp()
        cache_key = (backend, device_id(), sequence_length)
        pos = self._position_indices.get(cache_key)
        if pos is None:
            pos = backend.arange(sequence_length, dtype=backend.int64)
            self._position_indices[cache_key] = pos
        if start:
            pos = pos + start
        position_embedding = self.position_embedding(pos)
        
        return token_embedding + position_embedding

    def parameters(self):
        return (
            self.token_embedding.parameters() 
            + self.position_embedding.parameters()
        )

    def __call__(self, indices, start: int = 0):
        return self.forward(indices, start)
