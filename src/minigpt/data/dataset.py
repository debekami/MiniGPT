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
        self.tokens = np.array(tokens, dtype=np.int64)
        self.context_length = context_length
        self.stride = stride

    def __len__(self):
        sample_count = max(0, len(self.tokens) - self.context_length)
        return (sample_count + self.stride - 1) // self.stride

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError("Index out of range")
        
        start = index * self.stride
        x = self.tokens[start : start + self.context_length]
        
        y = self.tokens[start + 1 : start + self.context_length + 1]
        
        return (x, y)
