import numpy as np

def he_normal(input_size: int, output_size: int):
    return np.random.randn(input_size, output_size) * np.sqrt(2 / input_size)