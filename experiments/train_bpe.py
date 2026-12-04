import time
from pathlib import Path

import numpy as np

from minigpt.autograd.tensor_optim import AdamW
from minigpt.data.dataloader import DataLoader
from minigpt.data.dataset import TextDataset
from minigpt.generation.generator import generate
from minigpt.models.gpt import GPT
from minigpt.serialization.checkpoint import load_checkpoint
from minigpt.tokenizer.bpe import BPETokenizer
from minigpt.training.early_stopping import EarlyStopping
from minigpt.training.gpt_trainer import GPTTrainer

np.random.seed(42)

text = Path("datasets/corpus.txt").read_text(encoding="utf-8")
text = text.lower()

# Split NA TEKŚCIE (nie na tokenach) — BPE widzi tylko train.
split_index = int(len(text) * 0.8)
train_text = text[:split_index]
val_text = text[split_index:]

# BPE trenowany TYLKO na train_text.
tokenizer = BPETokenizer()
tokenizer.fit(train_text, vocab_size=512)

train_tokens = tokenizer.encode(train_text)
val_tokens = tokenizer.encode(val_text)

context_length = 64

train_dataset = TextDataset(train_tokens, context_length)
val_dataset = TextDataset(val_tokens, context_length)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

model = GPT(
    vocab_size=tokenizer.vocab_size,
    context_length=context_length,
    embedding_dim=16,
    num_heads=2,
    num_layers=1
)

optimizer = AdamW(
    model.parameters(),
    learning_rate=0.001,
    weight_decay=0.01
)

trainer = GPTTrainer(model, optimizer)

print("Vocabulary size:", tokenizer.vocab_size)
print("Total tokens (train):", len(train_tokens))
print("Total tokens (val):", len(val_tokens))
print("Training examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))
print("Batches per epoch:", len(train_loader))
print("Total parameters:", sum(p.data.size for p in model.parameters()))

print("\nTraining started:\n")

start_time = time.perf_counter()

early_stopping = EarlyStopping(patience=3, min_delta=0.0)

history = trainer.fit(
    train_loader,
    epochs=10,
    validation_loader=val_loader,
    early_stopping=early_stopping,
    checkpoint_path="checkpoints/minigpt-bpe-v1",
    tokenizer=tokenizer
)

print("\nBest epoch:", history["best_epoch"])
print("Best validation loss:", history["best_val_loss"])
print("Completed epochs:", len(history["loss"]))

elapsed = time.perf_counter() - start_time
print("\nTraining time:", round(elapsed, 2), "s")

model, tokenizer = load_checkpoint("checkpoints/minigpt-bpe-v1")

prompt = train_text[:20]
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