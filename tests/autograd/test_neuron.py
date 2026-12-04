import pytest

from minigpt.autograd.neuron import Neuron
from minigpt.autograd.value import Value


def test_neuron_forward_backward():
    neuron = Neuron(2)

    neuron.weights[0].data = 2.0
    neuron.weights[1].data = 3.0
    neuron.bias.data = 1.0

    output = neuron.forward([1.0, 2.0])
    output.backward()

    assert output.data == pytest.approx(9.0)
    assert neuron.weights[0].grad == pytest.approx(1.0)
    assert neuron.weights[1].grad == pytest.approx(2.0)
    assert neuron.bias.grad == pytest.approx(1.0)


def test_neuron_parameters():
    neuron = Neuron(3)

    parameters = neuron.parameters()

    assert len(parameters) == 4

    for parameter in parameters:
        assert isinstance(parameter, Value)

    for i in range(3):
        assert parameters[i] is neuron.weights[i]

    assert parameters[-1] is neuron.bias