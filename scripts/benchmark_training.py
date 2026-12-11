"""Measure pretraining speed (tokens per second) on random data.

Nothing is saved and no dataset is needed; the model has the configuration
from train_model.py. On Kaggle with GPU T4 x2:

    python scripts/benchmark_training.py --gpus 1 2

--small runs a tiny model on the CPU, only to check that the script works.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from minigpt.autograd.tensor_optim import AdamW
from minigpt.autograd.xp import get_xp, set_gpu
from minigpt.models.gpt import GPT
from minigpt.training.data_parallel import DataParallel
from minigpt.training.gpt_trainer import GPTTrainer


def measure(gpus, config, batch_per_gpu, steps, warmup):
    np.random.seed(0)
    model = GPT(**config)
    optimizer = AdamW(model.parameters(), learning_rate=1e-3)
    parallel = DataParallel(model, gpus) if gpus > 1 else None
    trainer = GPTTrainer(model, optimizer, max_grad_norm=1.0, data_parallel=parallel)
    rng = np.random.default_rng(0)
    shape = (batch_per_gpu * gpus, config["context_length"])

    def step():
        tokens = rng.integers(0, config["vocab_size"], size=shape)
        loss, _, _ = trainer.train_step(tokens, tokens, defer_metrics=True)
        return loss

    for _ in range(warmup):  # memory pools, kernel compilation
        float(step())
    trainer._synchronize_device()
    started = time.perf_counter()
    for _ in range(steps):
        loss = step()
    float(loss)
    trainer._synchronize_device()
    elapsed = time.perf_counter() - started
    tokens = steps * shape[0] * shape[1]
    return elapsed / steps, tokens / elapsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1])
    parser.add_argument("--batch", type=int, default=16, help="examples per GPU")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args(argv)

    if args.small:
        config = {"vocab_size": 64, "context_length": 16, "embedding_dim": 16,
                  "num_heads": 2, "num_layers": 1}
        set_gpu(False)
        warmup = 1
    else:
        import train_model

        config = {
            "vocab_size": train_model.VOCAB_SIZE,
            "context_length": train_model.CONTEXT_LENGTH,
            "embedding_dim": train_model.EMBEDDING_DIM,
            "num_heads": train_model.NUM_HEADS,
            "num_layers": train_model.NUM_LAYERS,
            "dropout": train_model.DROPOUT,
            "tie_embeddings": train_model.TIE_EMBEDDINGS,
        }
        set_gpu(True)
        warmup = 3
    print(f"Model: {config}, backend {get_xp().__name__}")
    results = {}
    for gpus in args.gpus:
        seconds, speed = measure(gpus, config, args.batch, args.steps, warmup)
        results[gpus] = speed
        print(f"{gpus} GPU: {seconds:.3f} s/krok, {speed:,.0f} tok/s "
              f"(batch {args.batch * gpus} x {config['context_length']})")
    if 1 in results and len(results) > 1:
        for gpus, speed in results.items():
            if gpus > 1:
                print(f"Przyspieszenie {gpus} GPU: {speed / results[1]:.2f}x")


if __name__ == "__main__":
    main()
