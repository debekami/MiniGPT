import pytest
import numpy as np

from minigpt.optim.sgd import SGD
from minigpt.nn.layers import Dense
from minigpt.nn.activations import ReLU
from minigpt.nn.sequential import Sequential

def test_sgd_step():
    sgd = SGD(0.01)
    
    result = sgd.step(1.4, -30)
    
    assert result == pytest.approx(1.7)
    
def test_sgd_step_model():
    layer1 = Dense(1, 2)
    layer1.weights = np.array([[2.0, -3.0]])
    layer1.bias = np.array([0.0, 0.0])

    layer2 = Dense(2, 1)
    layer2.weights = np.array([[4.0], [5.0]])
    layer2.bias = np.array([1.0])
    
    original_weights = layer1.weights

    model = Sequential([
        layer1,
        ReLU(),
        layer2
    ])

    optimizer = SGD(learning_rate=0.1)

    inputs = np.array([2.0])
    gradient = np.array([1.0])
    
    model.forward(inputs)
    
    model.backward(gradient)
    
    optimizer.step_model(model)
    
    np.testing.assert_allclose(layer1.weights, [[1.2, -3.0]])
    np.testing.assert_allclose(layer1.bias, [-0.4, 0.0])
    np.testing.assert_allclose(layer2.weights, [[3.6], [5.0]])
    np.testing.assert_allclose(layer2.bias, [0.9])
    
    assert layer1.weights is original_weights