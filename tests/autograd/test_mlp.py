import pytest

from minigpt.autograd.mlp import MLP
from minigpt.autograd.value import Value


def test_mlp_forward_backward():
    model = MLP(2, [3, 3, 1])

    for parameter in model.parameters():
        parameter.data = 1.0

    outputs = model.forward([1.0, 2.0])
    outputs[0].backward()

    assert len(outputs) == 1
    assert outputs[0].data == pytest.approx(40.0)
    assert model.parameters()[0].grad == pytest.approx(3.0)


def test_mlp_parameters():
    model = MLP(2, [3, 3, 1])

    parameters = model.parameters()

    assert len(model.layers) == 3
    assert len(parameters) == 25

    for parameter in parameters:
        assert isinstance(parameter, Value)