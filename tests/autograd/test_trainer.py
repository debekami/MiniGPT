import pytest

from minigpt.autograd.mlp import MLP
from minigpt.autograd.optim import SGD
from minigpt.autograd.trainer import Trainer


def test_trainer_fit():
    model = MLP(1, [1])

    for parameter in model.parameters():
        parameter.data = 0.0

    optimizer = SGD(
        model.parameters(),
        learning_rate=0.05
    )

    trainer = Trainer(model, optimizer)

    X = [[1.0], [2.0], [3.0]]
    y = [5.0, 8.0, 11.0]

    history = trainer.fit(
        X,
        y,
        epochs=100,
        verbose=False
    )

    assert len(history) == 100
    assert history[0] == pytest.approx(70.0)
    assert history[-1] < history[0]
    assert history[-1] < 0.1