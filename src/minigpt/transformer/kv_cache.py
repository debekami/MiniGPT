from minigpt.autograd.xp import get_xp


class LayerCache:
    """Keys and values one attention layer has already computed.

    The entries live in ``[start, end)`` of a buffer twice the window long.
    Evicting the oldest entries only moves ``start``; when a new entry does
    not fit at the end, the kept ones are moved to the front once. So a
    sliding window costs one copy of the window every ``capacity`` tokens
    instead of one per token.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        # Positions written so far, also the evicted ones (for RoPE).
        self.position = 0
        self._start = 0
        self._end = 0
        self._keys = None
        self._values = None

    @property
    def length(self) -> int:
        """Entries the next tokens can attend to."""
        return self._end - self._start

    def evict(self, count: int):
        """Forget the ``count`` oldest entries."""
        self._start += min(count, self.length)

    def append(self, keys, values):
        """Store new positions and return the keys and values of all of them."""
        batch, count, width = keys.shape
        if self.length + count > self.capacity:
            raise ValueError("KV cache is full")
        if self._keys is None:
            xp = get_xp()
            shape = (batch, 2 * self.capacity, width)
            self._keys = xp.empty(shape, dtype=keys.dtype)
            self._values = xp.empty(shape, dtype=values.dtype)
        if self._end + count > self._keys.shape[1]:
            kept = self.length
            # Copies: the source and the destination may overlap.
            self._keys[:, :kept] = self._keys[:, self._start:self._end].copy()
            self._values[:, :kept] = self._values[:, self._start:self._end].copy()
            self._start, self._end = 0, kept
        self._keys[:, self._end:self._end + count] = keys
        self._values[:, self._end:self._end + count] = values
        self._end += count
        self.position += count
        return (
            self._keys[:, self._start:self._end],
            self._values[:, self._start:self._end],
        )


class KVCache:
    """Lets the model read each token once while generating text.

    With RoPE the cache can slide: make_room() drops the oldest tokens so
    that the newest ones still fit into the context. Attention depends only
    on distances there, so the kept keys stay valid. A model with a learned
    position table cannot slide (its positions are absolute).
    """

    def __init__(self, num_layers: int, context_length: int):
        self.layers = [LayerCache(context_length) for _ in range(num_layers)]
        self.context_length = context_length

    @property
    def length(self) -> int:
        return self.layers[0].length if self.layers else 0

    @property
    def position(self) -> int:
        """Tokens read so far, including the ones that slid out."""
        return self.layers[0].position if self.layers else 0

    def make_room(self, count: int) -> int:
        """Evict the oldest tokens so ``count`` new ones fit; return how many."""
        if count > self.context_length:
            raise ValueError("More new tokens than the context can hold")
        evicted = max(0, self.length + count - self.context_length)
        if evicted:
            for layer in self.layers:
                layer.evict(evicted)
        return evicted
