import numbers
from typing import Protocol

import numpy as np
from minigpt.autograd.xp import get_xp

from minigpt.models.gpt import GPT
from minigpt.generation.sampling import sample_token
from minigpt.autograd.grad_mode import no_grad


class TokenizerLike(Protocol):
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


def generate(
    model: GPT,
    tokenizer: TokenizerLike,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.0,
    top_k: int | None = None
):
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, numbers.Integral):
        raise ValueError("max_new_tokens must be a non-negative integer")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")

    generated = tokenizer.encode(prompt)
    
    if not generated:
        raise ValueError("Prompt cannot be empty")
    
    eos_id = getattr(tokenizer, "eos_id", None)
    context_length = model.context_length
    if isinstance(context_length, bool) or not isinstance(context_length, numbers.Integral) or context_length <= 0:
        raise ValueError("Model context_length must be a positive integer")

    # GPT stores training state on transformer blocks. Preserve each block's
    # previous state, including mixed states, if generation raises an error.
    blocks = getattr(model, "blocks", ())
    training_states = [getattr(block, "training", None) for block in blocks]
    try:
        model.set_training(False)
        with no_grad():
            for _ in range(max_new_tokens):
                context = generated[-context_length:]
                inputs = np.array([context], dtype=np.int64)
                logits = model(inputs)
                logits_data = getattr(logits, "data", logits)
                if getattr(logits_data, "ndim", None) != 3:
                    raise ValueError("Model logits must have shape (batch, sequence, vocabulary)")
                if logits_data.shape[0] != 1 or logits_data.shape[1] != len(context):
                    raise ValueError("Model logits do not match the input batch and sequence")
                next_logits = logits_data[0, -1, :]
                backend = get_xp()
                if hasattr(backend, "asnumpy"):
                    next_logits = backend.asnumpy(next_logits)
                next_token = sample_token(next_logits, temperature=temperature, top_k=top_k)
                if eos_id is not None and next_token == eos_id:
                    break
                generated.append(next_token)
    finally:
        for block, training in zip(blocks, training_states):
            if training is not None:
                block.training = training

    return tokenizer.decode(generated)
