import pytest

from minigpt.autograd.layer import Layer
from minigpt.autograd.value import Value


def test_layer_forward():
    layer = Layer(2, 2)

    layer.neurons[0].weights[0].data = 2.0
    layer.neurons[0].weights[1].data = 3.0
    layer.neurons[0].bias.data = 1.0

    layer.neurons[1].weights[0].data = 4.0
    layer.neurons[1].weights[1].data = 5.0
    layer.neurons[1].bias.data = 2.0

    outputs = layer.forward([1.0, 2.0])

    assert len(outputs) == 2
    assert outputs[0].data == pytest.approx(9.0)
    assert outputs[1].data == pytest.approx(16.0)

    result = outputs[0] + outputs[1]
    result.backward()

    gradients = [
        parameter.grad
        for parameter in layer.parameters()
    ]

    assert gradients == pytest.approx(
        [1.0, 2.0, 1.0, 1.0, 2.0, 1.0]
    )


def test_layer_parameters():
    layer = Layer(2, 2)

    parameters = layer.parameters()

    assert len(parameters) == 6

    for parameter in parameters:
        assert isinstance(parameter, Value)