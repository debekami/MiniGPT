import numpy as np

weights = np.array([0.5, 0.8, -0.3])
gradient = np.array([0.2, 0.4, -0.1])

parameter = weights

learning_rate = 0.1

parameter -= learning_rate * gradient

print("Parameter:", parameter)
print("Weights:", weights)

print("Same object:", parameter is weights)