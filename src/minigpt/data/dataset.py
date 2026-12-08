import numpy as np


class TextDataset:
    def __init__(
        self,
        tokens: list[int],
        context_length: int,
        stride: int = 1,
    ):
        if context_length <= 0:
            raise ValueError("context_length must be greater than 0")
        if stride <= 0:
            raise ValueError("stride must be greater than 0")
        # Arrays (e.g. a uint16 memmap) stay as they are, so a large corpus is
        # read from disk window by window instead of being copied to RAM.
        if not isinstance(tokens, np.ndarray):
            tokens = np.array(tokens, dtype=np.int64)
        self.tokens = tokens
        self.context_length = context_length
        self.stride = stride

    def __len__(self):
        sample_count = max(0, len(self.tokens) - self.context_length)
        return (sample_count + self.stride - 1) // self.stride

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError("Index out of range")
        
        start = index * self.stride
        window = np.asarray(
            self.tokens[start : start + self.context_length + 1],
            dtype=np.int64,
        )
        x = window[:-1]
        y = window[1:]
        
        return (x, y)
