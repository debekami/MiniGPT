import numpy as np
import pytest

from minigpt.nn.neuron import Neuron


def test_neuron_forward():
    neuron = Neuron(input_size=2)

    neuron.weights = np.array([0.5, 0.8])
    neuron.bias = 0.1

    prediction = neuron.forward(np.array([2, 3]))

    assert prediction == pytest.approx(3.5)
    
    
def test_neuron_backward():
    neuron = Neuron(input_size=3)
    
    inputs = np.array([2, 4, 6])
    
    gradient = -2.0
    
    neuron.forward(inputs)
    
    weight_gradients, bias_gradient = neuron.backward(gradient)
    
    np.testing.assert_allclose(weight_gradients, [-4, -8, -12])
    assert bias_gradient == -2.0