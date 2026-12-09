import numbers
from collections.abc import Callable
from typing import Protocol

import numpy as np
from minigpt.autograd.xp import get_xp

from minigpt.models.gpt import GPT
from minigpt.generation.sampling import apply_repetition_penalty, sample_token
from minigpt.autograd.grad_mode import no_grad


# Repetition is judged on this many latest tokens of the answer.
REPETITION_WINDOW = 64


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
    top_k: int | None = None,
    repetition_penalty: float = 1.0,
    on_text: Callable[[str], bool | None] | None = None,
    tool: Callable[[str], str | None] | None = None,
):
    """Return the prompt with its continuation.

    ``on_text`` is called after every new token with the whole continuation so
    far. Its last character can be incomplete (U+FFFD) until the next token.
    Returning True from it ends the generation there.

    ``tool`` gets the continuation after every token that ends with "=". If
    it returns text (a calculator result), that text is added as if the
    model had written it, and the model goes on from there.
    """
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, numbers.Integral):
        raise ValueError("max_new_tokens must be a non-negative integer")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")

    if (
        isinstance(repetition_penalty, bool)
        or not isinstance(repetition_penalty, numbers.Real)
        or not np.isfinite(repetition_penalty)
        or repetition_penalty < 1
    ):
        raise ValueError("repetition_penalty must be a finite number >= 1")

    generated = tokenizer.encode(prompt)
    
    if not generated:
        raise ValueError("Prompt cannot be empty")
    
    prompt_length = len(generated)
    eos_id = getattr(tokenizer, "eos_id", None)
    # Answer tokens that count as repetition. Digits do not: 1000 is fine.
    penalized: list[int] = []
    context_length = model.context_length
    if isinstance(context_length, bool) or not isinstance(context_length, numbers.Integral) or context_length <= 0:
        raise ValueError("Model context_length must be a positive integer")

    # GPT stores training state on transformer blocks. Preserve each block's
    # previous state, including mixed states, if generation raises an error.
    blocks = getattr(model, "blocks", ())
    training_states = [getattr(block, "training", None) for block in blocks]
    try:
        model.set_training(False)
        # Positions are absolute, so once the window starts sliding the cached
        # tokens no longer match and every step has to read the window again.
        cache = model.new_cache() if isinstance(model, GPT) else None
        with no_grad():
            for _ in range(max_new_tokens):
                context = generated[-context_length:]
                use_cache = cache is not None and len(generated) <= context_length
                if use_cache:
                    unread = np.array([generated[cache.length:]], dtype=np.int64)
                    logits = model(unread, cache)
                else:
                    logits = model(np.array([context], dtype=np.int64))
                logits_data = getattr(logits, "data", logits)
                if getattr(logits_data, "ndim", None) != 3:
                    raise ValueError("Model logits must have shape (batch, sequence, vocabulary)")
                if logits_data.shape[0] != 1 or logits_data.shape[1] != (
                    1 if use_cache else len(context)
                ):
                    raise ValueError("Model logits do not match the input batch and sequence")
                next_logits = logits_data[0, -1, :]
                backend = get_xp()
                if hasattr(backend, "asnumpy"):
                    next_logits = backend.asnumpy(next_logits)
                next_logits = apply_repetition_penalty(
                    next_logits,
                    penalized[-REPETITION_WINDOW:],
                    repetition_penalty,
                )
                next_token = sample_token(next_logits, temperature=temperature, top_k=top_k)
                if eos_id is not None and next_token == eos_id:
                    break
                generated.append(next_token)
                if repetition_penalty != 1.0 and not (
                    tokenizer.decode([next_token]).strip().isdigit()
                ):
                    penalized.append(next_token)
                if on_text is not None and on_text(
                    tokenizer.decode(generated[prompt_length:])
                ) is True:
                    break
                if tool is not None and tokenizer.decode([next_token]).endswith("="):
                    output = tool(tokenizer.decode(generated[prompt_length:]))
                    if output:
                        # Read by the model at the next step (the cache
                        # takes every token it has not seen yet).
                        generated.extend(tokenizer.encode(output))
    finally:
        for block, training in zip(blocks, training_states):
            if training is not None:
                block.training = training

    return tokenizer.decode(generated)
