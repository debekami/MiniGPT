from minigpt.autograd.xp import get_xp


class LayerCache:
    """Keys and values one attention layer has already computed."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.length = 0
        self._keys = None
        self._values = None

    def append(self, keys, values):
        """Store new positions and return the keys and values of all of them."""
        batch, count, width = keys.shape
        end = self.length + count
        if end > self.capacity:
            raise ValueError("KV cache is full")
        if self._keys is None:
            xp = get_xp()
            shape = (batch, self.capacity, width)
            self._keys = xp.empty(shape, dtype=keys.dtype)
            self._values = xp.empty(shape, dtype=values.dtype)
        self._keys[:, self.length:end] = keys
        self._values[:, self.length:end] = values
        self.length = end
        return self._keys[:, :end], self._values[:, :end]


class KVCache:
    """Lets the model read each token once while generating text."""

    def __init__(self, num_layers: int, context_length: int):
        self.layers = [LayerCache(context_length) for _ in range(num_layers)]

    @property
    def length(self) -> int:
        return self.layers[0].length if self.layers else 0
