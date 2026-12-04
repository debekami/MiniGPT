import pytest

from minigpt.autograd.value import Value
from minigpt.autograd.optim import SGD


def test_sgd_step():
    w = Value(2.0)
    b = Value(1.0)

    optimizer = SGD([w, b], learning_rate=0.1)

    prediction = w * 3.0 + b
    loss = (prediction - 10.0) ** 2

    loss.backward()

    assert w.grad == pytest.approx(-18.0)
    assert b.grad == pytest.approx(-6.0)

    optimizer.step()

    assert w.data == pytest.approx(3.8)
    assert b.data == pytest.approx(1.6)


def test_sgd_zero_grad():
    w = Value(2.0)
    b = Value(1.0)

    w.grad = 5.0
    b.grad = 3.0

    optimizer = SGD([w, b])

    optimizer.zero_grad()

    assert w.grad == pytest.approx(0.0)
    assert b.grad == pytest.approx(0.0)

    assert w.data == pytest.approx(2.0)
    assert b.data == pytest.approx(1.0)