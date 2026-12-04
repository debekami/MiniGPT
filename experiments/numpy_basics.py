import numpy as np

scalar = np.array(5)

vector = np.array([2, 4, 6])

matrix = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print(scalar)
print(vector)
print(matrix)

inputs = np.array([3, 5, 2])
weights = np.array([0.4, 0.6, 0.5])

result = np.dot(inputs, weights)

print(result)

inputs = np.array([3, 5, 2])
weights = np.array([0.2, 0.6, 0.9])

result = np.dot(inputs, weights)

print(result)