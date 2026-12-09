import numpy as np


def apply_repetition_penalty(logits, recent_tokens, penalty: float):
    """Make recently used tokens less likely.

    Every earlier use divides the token's odds by ``penalty``, so a loop gets
    less attractive with each repetition while a single reuse costs little.
    """
    if penalty == 1.0 or len(recent_tokens) == 0:
        return logits
    tokens, counts = np.unique(np.asarray(recent_tokens), return_counts=True)
    logits = np.array(logits, dtype=np.float64)
    logits[tokens] -= np.log(penalty) * counts
    return logits


def sample_token(
    logits: np.ndarray,
    temperature: float = 1.0,
    top_k: int | None = None
) -> int:
    if isinstance(temperature, (bool, np.bool_)):
        raise ValueError("Temperature must be a finite non-negative number")
    try:
        temperature = float(temperature)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Temperature must be a finite non-negative number") from error
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("Temperature must be a finite non-negative number")

    logits = np.asarray(logits)
    if logits.ndim != 1 or logits.size == 0:
        raise ValueError("Logits must be a non-empty one-dimensional array")
    if not np.issubdtype(logits.dtype, np.number) or np.issubdtype(logits.dtype, np.complexfloating):
        raise ValueError("Logits must contain real numbers")
    logits = logits.astype(np.float64, copy=False)
    if np.isnan(logits).any() or np.isposinf(logits).any():
        raise ValueError("Logits cannot contain NaN or positive infinity")
    if not np.isfinite(logits).any():
        raise ValueError("Logits must contain at least one finite value")

    if top_k is not None and (
        isinstance(top_k, (bool, np.bool_))
        or not isinstance(top_k, (int, np.integer))
        or not 1 <= top_k <= logits.size
    ):
        raise ValueError("top_k must be an integer between 1 and the vocabulary size")

    if temperature == 0:
        return int(np.argmax(logits))

    # Subtract before dividing so even tiny temperatures cannot overflow the
    # largest logit to positive infinity.
    with np.errstate(over="ignore", invalid="ignore"):
        logits = (logits - np.max(logits)) / temperature

    if top_k is not None:
        top_indices = np.argsort(logits)[-top_k:]
        filtered_logits = np.full_like(logits, -np.inf)
        filtered_logits[top_indices] = logits[top_indices]
        logits = filtered_logits

    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    probabilities = exps / exps.sum()

    return int(np.random.choice(len(probabilities), p=probabilities))
