import numpy as np

from minigpt.nn.layers import Dense


def test_dense_init():
    layer = Dense(input_size=2, output_size=3)

    assert layer.weights.shape == (2, 3)
    assert layer.bias.shape == (3,)

    np.testing.assert_allclose(
        layer.bias, [0, 0, 0]
    )
    
def test_dense_forward():
    layer = Dense(input_size=2, output_size=3)
    
    layer.weights = np.array([
        [0.5,  0.2, -0.3],
        [0.8, -0.4,  0.6]
    ])
    
    layer.bias = np.array([0.1, 0.2, 0.3])
    
    inputs = np.array([2, 3])
    
    result = layer.forward(inputs)
    
    np.testing.assert_allclose(result, [3.5, -0.6, 1.5])
    
def test_dense_backward():
    layer = Dense(input_size=2, output_size=3)
        
    layer.weights = np.array([
        [0.5,  0.2, -0.3],
        [0.8, -0.4,  0.6]
    ])
    
    layer.bias = np.array([0.1, 0.2, 0.3])
    
    inputs = np.array([2, 3])
    
    layer.forward(inputs)
    
    gradient = np.array([-1.0, 2.0, -3.0])
    
    input_gradients = layer.backward(gradient)
    
    np.testing.assert_allclose(
        layer.weight_gradients,
        [[-2, 4, -6], [-3, 6, -9]]
    )

    np.testing.assert_allclose(
        layer.bias_gradients,
        [-1, 2, -3]
    )

    np.testing.assert_allclose(
        input_gradients,
        [0.8, -3.4]
    )
    
def test_dense_batch_forward():
    layer = Dense(2, 3)

    layer.weights = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])

    layer.bias = np.array([1.0, 2.0, 3.0])

    inputs = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])
    
    output = layer.forward(inputs)
    
    np.testing.assert_allclose(output, [
        [10.0, 14.0, 18.0],
        [20.0, 28.0, 36.0]
    ])
    
    assert output.shape == (2, 3)
    
def test_dense_batch_backward():
    layer = Dense(2, 3)
    
    layer.weights = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])

    layer.bias = np.array([1.0, 2.0, 3.0])

    inputs = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])
    
    layer.forward(inputs)
    
    gradient = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])
    
    input_gradients = layer.backward(gradient)
    
    np.testing.assert_allclose(layer.weight_gradients, [
        [13.0, 17.0, 21.0],
        [18.0, 24.0, 30.0]
    ])
    np.testing.assert_allclose(layer.bias_gradients, 
        [5.0, 7.0, 9.0]
    )
    np.testing.assert_allclose(input_gradients, [
        [14.0, 32.0],
        [32.0, 77.0]
    ])