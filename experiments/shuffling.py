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

indices = np.random.permutation(len(X))

X_shuffled = X[indices]
y_shuffled = y[indices]

print("Indices: ", indices)
print("X shuffled:\n", X_shuffled)
print("y shuffled:\n", y_shuffled)