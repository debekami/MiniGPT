from minigpt.nn.losses import mse, mse_derivative
import numpy as np


def test_mse():
    result = mse(7.0, 10.0)

    assert result == 9.0
    
def test_mse_zero():
    result = mse(10.0, 10.0)
    
    assert result == 0.0
    
def test_mse_derivative_negative():
    result = mse_derivative(7.0, 10.0)
    
    assert result == -6.0

def test_mse_derivative_positive():
    result = mse_derivative(12.0, 10.0)
    
    assert result == 4.0
    
def test_batch_mse():
    prediction = np.array([
        [2.0, 4.0],
        [6.0, 8.0]
    ])

    target = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])
    
    loss = mse(prediction, target)
    
    np.testing.assert_allclose(loss, 7.5)


def test_batch_mse_derivative():
    prediction = np.array([
        [2.0, 4.0],
        [6.0, 8.0]
    ])

    target = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])
    
    loss_gradient = mse_derivative(prediction, target)
    
    np.testing.assert_allclose(loss_gradient, [
        [0.5, 1.0],
        [1.5, 2.0]
    ])