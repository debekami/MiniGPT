import numpy as np

def mse(prediction, target):
    return np.mean((prediction-target)**2)

def mse_derivative(prediction, target):
    return (2 * (prediction - target)) / np.size(prediction)