import numpy as np

def mse(prediction, target):
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have the same shape")
    if prediction.size == 0:
        raise ValueError("Prediction and target cannot be empty")
    return np.mean((prediction - target) ** 2)

def mse_derivative(prediction, target):
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have the same shape")
    if prediction.size == 0:
        raise ValueError("Prediction and target cannot be empty")
    return (2 * (prediction - target)) / prediction.size
