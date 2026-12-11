import json
import os
import numpy as np

from minigpt.autograd.xp import get_xp

from pathlib import Path

from minigpt.models.gpt import GPT
from minigpt.tokenizer.character import Tokenizer
from minigpt.autograd.tensor_optim import AdamW


def _as_numpy(array):
    """Copy a NumPy- or CuPy-backed array to host memory for np.savez."""
    get = getattr(array, "get", None)
    return get() if callable(get) else np.asarray(array)


def _write_files(path, json_files, array_files):
    """Write every file to a .tmp sibling first, then swap them all in.

    An interruption while writing leaves the previous checkpoint untouched.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    names = [*array_files, *json_files]
    try:
        for name, arrays in array_files.items():
            with open(path / f"{name}.tmp", "wb") as f:
                np.savez(f, **arrays)
        for name, data in json_files.items():
            with open(path / f"{name}.tmp", "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        for name in names:
            os.replace(path / f"{name}.tmp", path / name)
    finally:
        for name in names:
            (path / f"{name}.tmp").unlink(missing_ok=True)


def _model_files(model, tokenizer):
    config = {
        "vocab_size": model.vocab_size,
        "context_length": model.context_length,
        "embedding_dim": model.embedding_dim,
        "num_heads": model.num_heads,
        "num_layers": model.num_layers,
        "expansion_factor": model.expansion_factor,
        "dropout": model.dropout
    }
    # Written only when used, so older checkpoints keep their exact config.
    if getattr(model, "tie_embeddings", False):
        config["tie_embeddings"] = True
    if getattr(model, "positional", "learned") != "learned":
        config["positional"] = model.positional
    if getattr(model, "norm_type", "layernorm") != "layernorm":
        config["norm"] = model.norm_type
    if getattr(model, "feed_forward", "gelu") != "gelu":
        config["feed_forward"] = model.feed_forward

    if hasattr(tokenizer, "save"):
        tokenizer_data = tokenizer.save()
    else:
        tokenizer_data = {
            "type": "char",
            "char_to_id": tokenizer.char_to_id
        }

    weights = {
        f"parameter_{i}": _as_numpy(parameter.data)
        for i, parameter in enumerate(model.parameters())
    }

    return (
        {"config.json": config, "tokenizer.json": tokenizer_data},
        {"weights.npz": weights},
    )


def save_checkpoint(
    model: GPT,
    tokenizer: Tokenizer,
    path: str
):
    _write_files(path, *_model_files(model, tokenizer))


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
        parameter.data[...] = get_xp().asarray(saved_data)

    return model, tokenizer


def save_training_checkpoint(
    model: GPT,
    tokenizer: Tokenizer,
    optimizer: AdamW,
    epoch: int,
    path: str,
    best_val_loss: float | None = None,
    early_stopping=None,
    extra_metadata: dict | None = None,
):
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Training checkpoint epoch must be a non-negative integer")
    if best_val_loss is not None and (
        not isinstance(best_val_loss, (int, float)) or np.isnan(best_val_loss)
    ):
        raise ValueError("Invalid best validation loss")
    json_files, array_files = _model_files(model, tokenizer)

    state = optimizer.state_dict()

    m = state.pop("m")
    v = state.pop("v")

    json_files["optimizer.json"] = state

    arrays = {}

    for i, moment in enumerate(m):
        arrays[f"m_{i}"] = _as_numpy(moment)

    for i, moment in enumerate(v):
        arrays[f"v_{i}"] = _as_numpy(moment)

    array_files["optimizer.npz"] = arrays

    json_files["training.json"] = {
        **(extra_metadata or {}),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "early_stopping": (
            early_stopping.state_dict()
            if early_stopping is not None
            else None
        ),
    }

    _write_files(path, json_files, array_files)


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
    if not isinstance(training_data, dict):
        raise ValueError("Training checkpoint metadata must be an object")

    optimizer = AdamW(model.parameters(), learning_rate=learning_rate)
    optimizer_files = (path / "optimizer.json", path / "optimizer.npz")
    if optimizer_files[0].exists() != optimizer_files[1].exists():
        raise ValueError("Training checkpoint has incomplete optimizer files")
    optimizer_restored = all(file.exists() for file in optimizer_files)
    if training_file.exists() and not optimizer_restored:
        raise ValueError("Training checkpoint is missing optimizer state")

    if optimizer_restored:
        with open(optimizer_files[0], "r", encoding="utf-8") as f:
            state = json.load(f)

        count = len(model.parameters())
        try:
            with np.load(optimizer_files[1], allow_pickle=False) as data:
                expected_arrays = {
                    name
                    for index in range(count)
                    for name in (f"m_{index}", f"v_{index}")
                }
                if set(data.files) != expected_arrays:
                    raise ValueError("Unexpected optimizer array names")
                state["m"] = [data[f"m_{i}"] for i in range(count)]
                state["v"] = [data[f"v_{i}"] for i in range(count)]
        except (KeyError, OSError, ValueError) as error:
            raise ValueError("Training checkpoint has invalid optimizer arrays") from error

        optimizer.load_state_dict(state)

    saved_epoch = training_data.get("epoch", 0)
    if isinstance(saved_epoch, bool) or not isinstance(saved_epoch, int) or saved_epoch < 0:
        raise ValueError("Training checkpoint has invalid epoch")
    epoch = saved_epoch
    best_val_loss = training_data.get("best_val_loss")
    if best_val_loss is not None and (
        not isinstance(best_val_loss, (int, float)) or np.isnan(best_val_loss)
    ):
        raise ValueError("Training checkpoint has invalid best validation loss")
    early_stopping_state = training_data.get("early_stopping")
    if early_stopping_state is not None:
        from minigpt.training.early_stopping import EarlyStopping

        early_stopping = EarlyStopping()
        early_stopping.load_state_dict(early_stopping_state)
        early_stopping_state = early_stopping.state_dict()
    training_data["optimizer_restored"] = optimizer_restored
    training_data["early_stopping"] = early_stopping_state
    result = (model, tokenizer, optimizer, epoch)
    if return_metadata:
        return (*result, training_data)
    return result
