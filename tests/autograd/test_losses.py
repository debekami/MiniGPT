import pytest

from minigpt.autograd.value import Value
from minigpt.autograd.losses import mse


def test_mse_backward():
    predictions = [
        Value(2.0),
        Value(4.0),
        Value(6.0)
    ]

    targets = [3.0, 6.0, 9.0]

    loss = mse(predictions, targets)
    loss.backward()

    assert loss.data == pytest.approx(14 / 3)

    assert predictions[0].grad == pytest.approx(-2 / 3)
    assert predictions[1].grad == pytest.approx(-4 / 3)
    assert predictions[2].grad == pytest.approx(-2.0)