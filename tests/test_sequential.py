import numpy as np

from minigpt.nn.layers import Dense
from minigpt.nn.activations import ReLU
from minigpt.nn.sequential import Sequential

def test_sequential_forward():
    layer1 = Dense(1, 2)
    layer1.weights = np.array([[2.0, -3.0]])
    layer1.bias = np.array([0.0, 0.0])

    layer2 = Dense(2, 1)
    layer2.weights = np.array([[4.0], [5.0]])
    layer2.bias = np.array([1.0])

    model = Sequential([
        layer1,
        ReLU(),
        layer2
    ])

    inputs = np.array([2.0])
    output = model.forward(inputs)

    np.testing.assert_allclose(output, [17.0])
    
def test_sequential_backward():
    layer1 = Dense(1, 2)
    layer1.weights = np.array([[2.0, -3.0]])
    layer1.bias = np.array([0.0, 0.0])

    layer2 = Dense(2, 1)
    layer2.weights = np.array([[4.0], [5.0]])
    layer2.bias = np.array([1.0])

    model = Sequential([
        layer1,
        ReLU(),
        layer2
    ])

    inputs = np.array([2.0])
    model.forward(inputs)
    
    gradient = np.array([1.0])
    input_gradients = model.backward(gradient)
    
    np.testing.assert_allclose(layer1.weight_gradients, [[8.0, 0.0]])
    np.testing.assert_allclose(layer1.bias_gradients, [4.0, 0.0])
    np.testing.assert_allclose(layer2.weight_gradients, [[4.0], [0.0]])
    np.testing.assert_allclose(layer2.bias_gradients, [1.0])
    np.testing.assert_allclose(input_gradients, [8.0])
    
def test_sequential_parameters():
    layer1 = Dense(1, 2)
    layer1.weights = np.array([[2.0, -3.0]])
    layer1.bias = np.array([0.0, 0.0])

    layer2 = Dense(2, 1)
    layer2.weights = np.array([[4.0], [5.0]])
    layer2.bias = np.array([1.0])

    model = Sequential([
        layer1,
        ReLU(),
        layer2
    ])

    inputs = np.array([2.0])
    model.forward(inputs)
    
    gradient = np.array([1.0])
    model.backward(gradient)
    
    parameters = model.parameters()
    
    total_parameters = 0
    
    for parameter, gradient in parameters:
        total_parameters += parameter.size
    
    assert len(parameters) == 4
    assert total_parameters == 7