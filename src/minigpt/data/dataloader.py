import numpy as np
from minigpt.autograd.xp import get_xp
xp = get_xp()

from minigpt.data.dataset import TextDataset


class DataLoader:
    def __init__(
        self,
        dataset: TextDataset,
        batch_size: int,
        shuffle: bool = True,
        use_gpu: bool = False
    ):
        self.dataset = dataset
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than 0")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.use_gpu = use_gpu

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        indices = np.arange(len(self.dataset))
        
        if self.shuffle:
            np.random.shuffle(indices)
        
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[
                start : start + self.batch_size
            ]
            
            batch_x = []
            batch_y = []
            
            for index in batch_indices:
                x, y = self.dataset[index]
                
                batch_x.append(x)
                batch_y.append(y)
                
            x_np = np.stack(batch_x)
            y_np = np.stack(batch_y)
            
            if self.use_gpu:
                yield xp.asarray(x_np), xp.asarray(y_np)
            else:
                yield x_np, y_np