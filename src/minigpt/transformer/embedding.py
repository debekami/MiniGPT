from minigpt.autograd.xp import device_id, get_xp
from minigpt.autograd.grad_mode import no_grad
from minigpt.autograd.tensor import Tensor
from minigpt.autograd.tensor_layers import Embedding



class GPTEmbedding:
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        learned_positions: bool = True,
    ):
        self.token_embedding = Embedding(vocab_size, embedding_dim)
        # With RoPE the positions live in the attention, not here.
        self.position_embedding = (
            Embedding(context_length, embedding_dim) if learned_positions else None
        )
        self.context_length = context_length
        self._position_indices = {}
        # NEFTune: noise on the token embeddings while training (0: off).
        self.neftune_alpha = 0.0
        self.training = True

    def forward(self, indices, start: int = 0):
        sequence_length = indices.shape[-1]
        
        if start + sequence_length > self.context_length:
            raise ValueError("Context length exceeded")
        
        token_embedding = self.token_embedding(indices)
        if self.neftune_alpha and self.training:
            token_embedding = self._add_noise(token_embedding)
        if self.position_embedding is None:
            return token_embedding
        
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

    def _add_noise(self, embedding):
        """NEFTune (Jain et al., 2023): uniform noise of scale
        alpha / sqrt(length * width) on every token embedding.

        The model cannot rely on the exact vector of a phrase it has seen
        many times, which makes fine-tuning on a small set memorize less.
        The noise is a constant: the gradient passes to the embedding as is.
        """
        xp = get_xp()
        _batch, length, width = embedding.data.shape
        scale = self.neftune_alpha / (length * width) ** 0.5
        noise = xp.random.uniform(-scale, scale, size=embedding.data.shape)
        with no_grad():
            noise = Tensor(noise.astype(embedding.data.dtype))
        return embedding + noise

    def parameters(self):
        if self.position_embedding is None:
            return self.token_embedding.parameters()
        return (
            self.token_embedding.parameters() 
            + self.position_embedding.parameters()
        )

    def __call__(self, indices, start: int = 0):
        return self.forward(indices, start)
