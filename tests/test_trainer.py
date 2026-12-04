import numpy as np
import pytest

from minigpt.nn.layers import Dense
from minigpt.nn.sequential import Sequential
from minigpt.optim.sgd import SGD
from minigpt.training.trainer import Trainer

def test_trainer_invalid_batch_size():
    model = Sequential([Dense(1, 1)])
    optimizer = SGD()
    trainer = Trainer(model, optimizer)

    X = np.array([[1.0], [2.0]])
    y = np.array([[2.0], [4.0]])

    with pytest.raises(ValueError):
        trainer.fit(X, y, batch_size=0)
        
def test_trainer_invalid_epochs():
    model = Sequential([Dense(1, 1)])
    optimizer = SGD()
    trainer = Trainer(model, optimizer)

    X = np.array([[1.0], [2.0]])
    y = np.array([[2.0], [4.0]])

    with pytest.raises(ValueError):
        trainer.fit(X, y, batch_size=2, epochs=0)
        
def test_trainer_empty_dataset():
    model = Sequential([Dense(1, 1)])
    optimizer = SGD()
    trainer = Trainer(model, optimizer)

    X = np.array([])
    y = np.array([])

    with pytest.raises(ValueError):
        trainer.fit(X, y, batch_size=2)
        
def test_trainer_mismatched_lengths():
    model = Sequential([Dense(1, 1)])
    optimizer = SGD()
    trainer = Trainer(model, optimizer)

    X = np.array([[1.0], [2.0]])
    y = np.array([[2.0]])

    with pytest.raises(ValueError):
        trainer.fit(X, y, batch_size=2)
        
def test_trainer_none_dataset():
    model = Sequential([Dense(1, 1)])
    optimizer = SGD()
    trainer = Trainer(model, optimizer)

    X = None
    y = np.array([[2.0], [4.0]])

    with pytest.raises(ValueError):
        trainer.fit(X, y, batch_size=2)