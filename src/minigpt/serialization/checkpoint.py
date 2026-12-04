import json
import numpy as np

from minigpt.autograd.xp import get_xp
xp = get_xp()

from pathlib import Path

from minigpt.models.gpt import GPT
from minigpt.tokenizer.character import Tokenizer
from minigpt.autograd.tensor_optim import AdamW


def _as_numpy(array):
    """Copy a NumPy- or CuPy-backed array to host memory for np.savez."""
    get = getattr(array, "get", None)
    return get() if callable(get) else np.asarray(array)


def save_checkpoint(
    model: GPT,
    tokenizer: Tokenizer,
    path: str
):
    path = Path(path)

    path.mkdir(parents=True, exist_ok=True)

    config = {
        "vocab_size": model.vocab_size,
        "context_length": model.context_length,
        "embedding_dim": model.embedding_dim,
        "num_heads": model.num_heads,
        "num_layers": model.num_layers,
        "expansion_factor": model.expansion_factor,
        "dropout": model.dropout
    }

    with open(path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    if hasattr(tokenizer, "save"):
        tokenizer_data = tokenizer.save()
    else:
        tokenizer_data = {
            "type": "char",
            "char_to_id": tokenizer.char_to_id
        }

    with open(path / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tokenizer_data, f, indent=4)

    weights = {
        f"parameter_{i}": _as_numpy(parameter.data)
        for i, parameter in enumerate(model.parameters())
    }

    np.savez(path / "weights.npz", **weights)


def load_checkpoint(path: str):
    path = Path(path)

    with open(path / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    model = GPT(**config)

    with open(path / "tokenizer.json", "r", encoding="utf-8") as f:
        tokenizer_data = json.load(f)

    tokenizer_type = tokenizer_data.get("type", "char")

    if tokenizer_type == "char":
        tokenizer = Tokenizer()
        tokenizer.char_to_id = tokenizer_data["char_to_id"]
        tokenizer.id_to_char = {
            token_id: char
            for char, token_id in tokenizer.char_to_id.items()
        }
        tokenizer.vocab_size = len(tokenizer.char_to_id)
    elif tokenizer_type == "bpe":
        from minigpt.tokenizer.bpe import BPETokenizer
        tokenizer = BPETokenizer.load(tokenizer_data)
    else:
        raise ValueError(f"Unsupported tokenizer type: {tokenizer_type!r}")

    parameters = model.parameters()

    with np.load(path / "weights.npz", allow_pickle=False) as weights:
        if len(weights.files) != len(parameters):
            raise ValueError(
                f"Parameter count mismatch: checkpoint has "
                f"{len(weights.files)} tensors, model expects "
                f"{len(parameters)}."
            )

        saved = [
            weights[f"parameter_{i}"]
            for i in range(len(parameters))
        ]

    for i, (parameter, saved_data) in enumerate(zip(parameters, saved)):
        if saved_data.shape != parameter.data.shape:
            raise ValueError(
                f"Parameter {i} shape mismatch: "
                f"checkpoint has {saved_data.shape}, "
                f"model expects {parameter.data.shape}."
            )

    for parameter, saved_data in zip(parameters, saved):
        parameter.data[...] = xp.asarray(saved_data)

    return model, tokenizer


def save_training_checkpoint(
    model: GPT,
    tokenizer: Tokenizer,
    optimizer: AdamW,
    epoch: int,
    path: str,
    best_val_loss: float | None = None,
):
    save_checkpoint(model, tokenizer, path)

    path = Path(path)

    state = optimizer.state_dict()

    m = state.pop("m")
    v = state.pop("v")

    with open(path / "optimizer.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=4)

    arrays = {}

    for i, moment in enumerate(m):
        arrays[f"m_{i}"] = _as_numpy(moment)

    for i, moment in enumerate(v):
        arrays[f"v_{i}"] = _as_numpy(moment)

    np.savez(path / "optimizer.npz", **arrays)

    with open(path / "training.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
            },
            f,
            indent=4,
        )


def load_training_checkpoint(
    path: str,
    learning_rate: float = 3e-4,
    return_metadata: bool = False,
):
    path = Path(path)

    model, tokenizer = load_checkpoint(path)

    training_file = path / "training.json"
    training_data = {}
    if training_file.exists():
        with open(training_file, "r", encoding="utf-8") as f:
            training_data = json.load(f)

    optimizer = AdamW(model.parameters(), learning_rate=learning_rate)
    optimizer_files = (path / "optimizer.json", path / "optimizer.npz")
    optimizer_restored = all(file.exists() for file in optimizer_files)

    if optimizer_restored:
        with open(optimizer_files[0], "r", encoding="utf-8") as f:
            state = json.load(f)

        count = len(model.parameters())
        with np.load(optimizer_files[1], allow_pickle=False) as data:
            state["m"] = [data[f"m_{i}"] for i in range(count)]
            state["v"] = [data[f"v_{i}"] for i in range(count)]

        optimizer.load_state_dict(state)

    epoch = int(training_data.get("epoch", 0))
    training_data["optimizer_restored"] = optimizer_restored
    result = (model, tokenizer, optimizer, epoch)
    if return_metadata:
        return (*result, training_data)
    return result
