import time
import numpy as np

from pathlib import Path

from minigpt.models.gpt import GPT
from minigpt.tokenizer.character import Tokenizer
from minigpt.data.dataset import TextDataset
from minigpt.data.dataloader import DataLoader
from minigpt.autograd.tensor_optim import AdamW
from minigpt.training.gpt_trainer import GPTTrainer
from minigpt.generation.generator import generate
from minigpt.serialization.checkpoint import save_checkpoint
from minigpt.serialization.checkpoint import (
    save_checkpoint,
    load_checkpoint
)


np.random.seed(42)

text = Path("datasets/corpus.txt").read_text(
    encoding="utf-8"
)

text = text.lower()
text = text[:10000]

model, tokenizer = load_checkpoint(
    "checkpoints/minigpt-corpus-v1"
)

tokens = tokenizer.encode(text)

# Train / Validation Split

split_index = int(len(tokens) * 0.8)

train_tokens = tokens[:split_index]
val_tokens = tokens[split_index:]

context_length = model.context_length

train_dataset = TextDataset(
    train_tokens,
    context_length
)

val_dataset = TextDataset(
    val_tokens,
    context_length
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)

optimizer = AdamW(
    model.parameters(),
    learning_rate=0.0005,
    weight_decay=0.01
)

trainer = GPTTrainer(model, optimizer)

# Dataset information

print("Vocabulary size:", tokenizer.vocab_size)
print("Total tokens:", len(tokens))

print("Training tokens:", len(train_tokens))
print("Validation tokens:", len(val_tokens))

print("Training examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))

print("Batches per epoch:", len(train_loader))

print("Total parameters:", sum(
    p.data.size for p in model.parameters()
))

# Training

print("Before training:", trainer.evaluate(val_loader))

print("\nTraining started:\n")

start_time = time.perf_counter()

history = trainer.fit(
    train_loader,
    epochs=3,
    validation_loader=val_loader
)

elapsed = time.perf_counter() - start_time

print("\nTraining time:", round(elapsed, 2), "s")

# Save model

save_checkpoint(
    model,
    tokenizer,
    "checkpoints/minigpt-corpus-v2"
)

# Text generation

prompt = text[:20]

print("\nGenerated text:\n")

for temperature in [0.0, 0.5, 1.0]:
    result = generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=200,
        temperature=temperature,
        top_k=min(10, tokenizer.vocab_size)
    )

    print("Temperature:", temperature)
    print(result)
    print()