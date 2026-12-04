import numpy as np

from minigpt.serialization.checkpoint import load_checkpoint
from minigpt.data.dataset import TextDataset
from minigpt.data.dataloader import DataLoader
from minigpt.training.gpt_trainer import GPTTrainer

model, tokenizer = load_checkpoint(
    "checkpoints/minigpt-v1"
)

text = "kot pije mleko " * 5

tokens = tokenizer.encode(text)

dataset = TextDataset(
    tokens,
    context_length=model.context_length
)

dataloader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False
)

trainer = GPTTrainer(
    model,
    optimizer=None
)

# Kopia parametrów przed ewaluacją

before = [
    p.data.copy()
    for p in model.parameters()
]

metrics = trainer.evaluate(dataloader)

print("Evaluation results:")
print("Loss:", metrics["loss"])
print("Accuracy:", metrics["accuracy"])
print("Perplexity:", metrics["perplexity"])

# Sprawdzenie, czy ewaluacja nie zmieniła wag

unchanged = all(
    np.array_equal(old, new.data)
    for old, new in zip(
        before,
        model.parameters()
    )
)

print("\nParameters unchanged:", unchanged)