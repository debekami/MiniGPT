import numbers
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from minigpt.autograd.xp import get_xp

from minigpt.models.gpt import GPT
from minigpt.generation.sampling import (
    apply_repetition_penalty,
    sample_token,
    validate_top_p,
)
from minigpt.autograd.grad_mode import no_grad
from minigpt.tokenizer.special import USER


# Repetition is judged on this many latest tokens of the answer.
REPETITION_WINDOW = 64
# Alternatives kept for every token of a trace.
TRACE_ALTERNATIVES = 5


def trace_entry(logits, token: int) -> dict:
    """How likely the model found ``token``, and its most likely tokens.

    Probabilities come from the logits the sampler saw (after the repetition
    penalty) at temperature 1: what the model itself expected, whatever the
    sampling settings were.
    """
    logits = np.asarray(logits, dtype=np.float64)
    exps = np.exp(logits - np.max(logits))
    probabilities = exps / exps.sum()
    count = min(TRACE_ALTERNATIVES, probabilities.size)
    top = np.argpartition(-probabilities, count - 1)[:count]
    top = top[np.argsort(-probabilities[top])]
    return {
        "id": int(token),
        "p": float(probabilities[token]),
        "top": [[int(index), float(probabilities[index])] for index in top],
    }


@dataclass
class SampleScore:
    """How likely the model found the tokens it wrote.

    Log-probabilities come from the same distribution as ``trace_entry``:
    the logits the sampler saw (after the repetition penalty) at
    temperature 1. Tokens written by a tool do not count; the token that
    ended the answer (EOS) does, so a confident ending counts too.
    """

    logprob_sum: float = 0.0
    token_count: int = 0

    @property
    def mean_logprob(self) -> float:
        """Average per token; -inf for an empty answer (it never wins)."""
        if not self.token_count:
            return float("-inf")
        return self.logprob_sum / self.token_count

    def add(self, logits, token: int) -> None:
        logits = np.asarray(logits, dtype=np.float64)
        shifted = logits - np.max(logits)
        self.logprob_sum += float(shifted[token] - np.log(np.exp(shifted).sum()))
        self.token_count += 1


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
    top_p: float | None = None,
    on_text: Callable[[str], bool | None] | None = None,
    tool: Callable[[str], str | None] | None = None,
    trace: list | None = None,
    return_logprobs: bool = False,
):
    """Return the prompt with its continuation.

    With ``return_logprobs`` the result is (text, SampleScore): the sum and
    mean of the log-probabilities of the tokens the model wrote (Best-of-N
    sampling ranks its samples by them, minigpt.generation.best_of_n).

    ``on_text`` is called after every new token with the whole continuation so
    far. Its last character can be incomplete (U+FFFD) until the next token.
    Returning True from it ends the generation there.

    ``tool`` gets the continuation after every token that ends with "=". If
    it returns text (a calculator result), that text is added as if the
    model had written it, and the model goes on from there.

    ``trace``, a list, gets one entry (``trace_entry``) for every token of
    the continuation, in order. Tokens written by the tool have "p" None.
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

    top_p = validate_top_p(top_p)

    generated = tokenizer.encode(prompt)
    
    if not generated:
        raise ValueError("Prompt cannot be empty")
    
    prompt_length = len(generated)
    score = SampleScore() if return_logprobs else None
    eos_id = getattr(tokenizer, "eos_id", None)
    # A model with role tokens that starts the user's turn is done too.
    stop_ids = {eos_id} - {None}
    user_id = (getattr(tokenizer, "special_tokens", None) or {}).get(USER)
    if user_id is not None:
        stop_ids.add(user_id)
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
        # With learned (absolute) positions the cached tokens stop matching
        # once the window slides, and every step has to read the window
        # again. With RoPE only distances count: the cache slides too, and
        # every token is still read once.
        cache = model.new_cache() if isinstance(model, GPT) else None
        sliding = cache is not None and getattr(model, "positional", "learned") == "rope"
        fed = 0  # tokens of ``generated`` the sliding cache has read
        with no_grad():
            for _ in range(max_new_tokens):
                context = generated[-context_length:]
                use_cache = cache is not None and (
                    sliding or len(generated) <= context_length
                )
                if sliding:
                    unread = generated[fed:]
                    if len(unread) > context_length:
                        # Only a too long prompt: read its last window afresh.
                        cache = model.new_cache()
                        unread = unread[-context_length:]
                    else:
                        cache.make_room(len(unread))
                    fed = len(generated)
                    logits = model(np.array([unread], dtype=np.int64), cache)
                elif use_cache:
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
                next_token = sample_token(
                    next_logits, temperature=temperature, top_k=top_k, top_p=top_p
                )
                if score is not None:
                    score.add(next_logits, next_token)
                if next_token in stop_ids:
                    break
                generated.append(next_token)
                if trace is not None:
                    trace.append(trace_entry(next_logits, next_token))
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
                        written = tokenizer.encode(output)
                        generated.extend(written)
                        if trace is not None:
                            trace += [{"id": token, "p": None, "top": []} for token in written]
    finally:
        for block, training in zip(blocks, training_states):
            if training is not None:
                block.training = training

    text = tokenizer.decode(generated)
    if score is not None:
        return text, score
    return text
