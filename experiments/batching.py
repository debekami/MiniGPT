import numpy as np

X = np.array([
    [-2.0],
    [-1.0],
    [0.0],
    [1.0],
    [2.0]
])

y = np.array([
    [4.0],
    [1.0],
    [0.0],
    [1.0],
    [4.0]
])

batch_size = 2

for i in range(0, len(X), batch_size):
    batch_X = X[i:i + batch_size]
    batch_y = y[i:i + batch_size]
    
    print("Batch X:\n", batch_X)
    print("Batch y:\n", batch_y)
    print("Shapes: ", batch_X.shape, batch_y.shape)