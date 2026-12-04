import numpy as np

from minigpt.serialization.checkpoint import (
    load_checkpoint,
    save_training_checkpoint,
    load_training_checkpoint
)
from minigpt.autograd.tensor_optim import AdamW
from minigpt.training.gpt_trainer import GPTTrainer

model, tokenizer = load_checkpoint(
    "checkpoints/minigpt-corpus-best"
)

optimizer = AdamW(
    model.parameters(),
    learning_rate=0.001
)

trainer = GPTTrainer(model, optimizer)

tokens = tokenizer.encode("w początkach")

inputs = np.array([tokens[:-1]])
targets = np.array([tokens[1:]])

trainer.train_step(inputs, targets)

path = "checkpoints/training-test"

save_training_checkpoint(
    model,
    tokenizer,
    optimizer,
    epoch=1,
    path=path
)

loaded_model, loaded_tokenizer, loaded_optimizer, epoch = (
    load_training_checkpoint(path)
)

print("Epoch:", epoch)

print("Optimizer steps:", loaded_optimizer.t)

print("Learning rate:", loaded_optimizer.learning_rate)

print("Weights identical:", all(
    np.array_equal(a.data, b.data)
    for a, b in zip(
        model.parameters(),
        loaded_model.parameters()
    )
))

print("First moments identical:", all(
    np.array_equal(a, b)
    for a, b in zip(optimizer.m, loaded_optimizer.m)
))

print("Second moments identical:", all(
    np.array_equal(a, b)
    for a, b in zip(optimizer.v, loaded_optimizer.v)
))

# Verify next training step

loaded_trainer = GPTTrainer(
    loaded_model,
    loaded_optimizer
)

trainer.train_step(inputs, targets)
loaded_trainer.train_step(inputs, targets)

print("Next training step identical:", all(
    np.array_equal(a.data, b.data)
    for a, b in zip(
        model.parameters(),
        loaded_model.parameters()
    )
))