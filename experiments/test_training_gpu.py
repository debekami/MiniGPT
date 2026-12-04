import sys
import time

MODE = sys.argv[1] if len(sys.argv) > 1 else "cpu"

from minigpt.autograd.xp import set_gpu, get_xp

set_gpu(MODE == "gpu")

import numpy as np

from pathlib import Path

from minigpt.models.gpt import GPT
from minigpt.tokenizer.bpe import BPETokenizer
from minigpt.data.dataset import TextDataset
from minigpt.data.dataloader import DataLoader
from minigpt.autograd.tensor_optim import AdamW
from minigpt.training.gpt_trainer import GPTTrainer


def main():
    print("MODE:", MODE)
    print("xp:", get_xp().__name__)

    text = Path("datasets/corpus.txt").read_text(encoding="utf-8")
    text = text.lower()
    text = text[:20000]

    tokenizer = BPETokenizer()
    tokenizer.fit(text, vocab_size=300)

    tokens = tokenizer.encode(text)

    split = int(len(tokens) * 0.9)
    train_tokens = tokens[:split]

    dataset = TextDataset(train_tokens, context_length=16)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    model = GPT(
        vocab_size=tokenizer.vocab_size,
        context_length=16,
        embedding_dim=16,
        num_heads=2,
        num_layers=1,
    )

    optimizer = AdamW(model.parameters(), learning_rate=0.001)
    trainer = GPTTrainer(model, optimizer)

    losses = []

    start = time.perf_counter()

    if MODE == "gpu":
        import cupy as cp
        loader = [
            (cp.asarray(inputs), cp.asarray(targets))
            for inputs, targets in loader
        ]

    for epoch in range(2):
        total_loss = 0.0
        total_tokens = 0

        for inputs, targets in loader:
            loss, correct, count = trainer.train_step(inputs, targets)
            total_loss += loss * count
            total_tokens += count

        epoch_loss = total_loss / total_tokens
        losses.append(epoch_loss)
        print(f"epoch {epoch + 1}: loss = {epoch_loss:.6f}")

    elapsed = time.perf_counter() - start

    print()
    print("losses:", losses)
    print("czas:", round(elapsed, 2), "s")

    if MODE == "gpu":
        print("typ danych modelu:", type(model.embedding.token_embedding.weights.data).__name__)
        print("typ gradientu:", type(model.embedding.token_embedding.weights.grad).__name__)

    print("=" * 50)
    print("SUKCES" if losses[-1] < losses[0] else "PORAŻKA: loss nie spada")


if __name__ == "__main__":
    main()