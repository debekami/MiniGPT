import numpy as np

from minigpt.autograd.xp import get_xp

from minigpt.autograd.grad_mode import is_grad_enabled
from minigpt.autograd.tensor import Tensor


def cross_entropy(logits: Tensor, targets: Tensor):
    if logits.data.shape != targets.data.shape:
        raise ValueError("Logits and targets must have the same shape")
    if logits.data.size == 0:
        raise ValueError("Logits and targets cannot be empty")
    if logits.data.ndim == 0 or logits.data.shape[-1] == 0:
        raise ValueError("Logits must contain a non-empty class dimension")
    if not bool(get_xp().all(get_xp().isfinite(targets.data))):
        raise ValueError("Targets must contain only finite values")
    if bool(get_xp().any(get_xp().isnan(logits.data) | get_xp().isposinf(logits.data))):
        raise ValueError("Logits cannot contain NaN or positive infinity")
    finite_classes = get_xp().any(get_xp().isfinite(logits.data), axis=-1)
    if not bool(get_xp().all(finite_classes)):
        raise ValueError("Each logits row must contain a finite class")
    if bool(get_xp().any(get_xp().isneginf(logits.data) & (targets.data != 0))):
        raise ValueError("Targets cannot select a class masked with negative infinity")

    maximum = get_xp().max(logits.data, axis=-1, keepdims=True)
    shifted = logits.data - maximum
    exp_sum = get_xp().sum(get_xp().exp(shifted), axis=-1, keepdims=True)
    log_exp_sum = get_xp().log(exp_sum)
    log_normalizer = maximum + log_exp_sum
    safe_logits = get_xp().where(targets.data != 0, logits.data, 0.0)
    loss_data = get_xp().mean(
        get_xp().sum(targets.data, axis=-1) * log_normalizer.squeeze(axis=-1)
        - get_xp().sum(safe_logits * targets.data, axis=-1)
    )
    return Tensor(
        loss_data,
        parents=(logits, targets),
        op="cross_entropy",
    )

def sparse_cross_entropy(
    logits: Tensor,
    targets: np.ndarray,
    mask=None,
    validate: bool = True,
    check_mask_sum: bool = True,
):
    """Mean cross-entropy over integer targets.

    validate=False skips the checks of array *contents*. Each of those makes
    the CPU wait for the GPU, which is expensive inside a training loop.
    check_mask_sum=False also skips the check that the mask is not all zero;
    only for a caller that has already checked it on the CPU.
    """
    if logits.data.ndim == 0 or logits.data.shape[-1] == 0:
        raise ValueError("Logits must contain a non-empty class dimension")
    # The loss is always computed in float32, also for float16 logits.
    logits_data = logits.data
    if logits_data.dtype == get_xp().float16:
        logits_data = logits_data.astype(get_xp().float32)

    raw_indices = get_xp().asarray(targets)
    if not get_xp().issubdtype(raw_indices.dtype, get_xp().integer):
        if not get_xp().issubdtype(raw_indices.dtype, get_xp().floating):
            raise ValueError("Targets must contain integer class indices")
        valid_integer_values = get_xp().isfinite(raw_indices) & (
            raw_indices == get_xp().floor(raw_indices)
        )
        if not bool(get_xp().all(valid_integer_values)):
            raise ValueError("Targets must contain integer class indices")
    indices = raw_indices.astype(get_xp().int64, copy=False)
    if indices.shape != logits_data.shape[:-1]:
        raise ValueError("Invalid targets shape")
    if indices.size == 0:
        raise ValueError("Targets cannot be empty")
    if validate and bool(get_xp().any((indices < 0) | (indices >= logits_data.shape[-1]))):
        raise ValueError("Target index out of range")
    if validate:
        if bool(get_xp().any(get_xp().isnan(logits_data) | get_xp().isposinf(logits_data))):
            raise ValueError("Logits cannot contain NaN or positive infinity")
        finite_classes = get_xp().any(get_xp().isfinite(logits_data), axis=-1)
        if not bool(get_xp().all(finite_classes)):
            raise ValueError("Each logits row must contain a finite class")

    loss_mask = None
    denominator = indices.size
    if mask is not None:
        loss_mask = get_xp().asarray(mask, dtype=get_xp().float32)
        if loss_mask.shape != indices.shape:
            raise ValueError("Invalid loss mask shape")
        if validate and not bool(get_xp().all(get_xp().isfinite(loss_mask))):
            raise ValueError("Loss mask must contain only finite values")
        if validate and bool(get_xp().any(loss_mask < 0)):
            raise ValueError("Loss mask cannot contain negative values")
        denominator = get_xp().sum(loss_mask)
        # Checked even without validate: an all-zero mask would divide by zero.
        if check_mask_sum and not bool(denominator > 0):
            raise ValueError("Loss mask must have a positive sum")

    target_logits = get_xp().take_along_axis(
        logits_data,
        indices[..., None],
        axis=-1,
    )
    if validate:
        invalid_masked_targets = get_xp().isneginf(target_logits)
        if loss_mask is not None:
            invalid_masked_targets &= loss_mask[..., None] > 0
        if bool(get_xp().any(invalid_masked_targets)):
            raise ValueError("Targets cannot select a class masked with negative infinity")

    maximum = get_xp().max(logits_data, axis=-1, keepdims=True)
    exps = get_xp().exp(logits_data - maximum)
    exp_sum = get_xp().sum(exps, axis=-1, keepdims=True)
    log_normalizer = get_xp().log(exp_sum) + maximum
    token_losses = (log_normalizer - target_logits).squeeze(axis=-1)
    if mask is None:
        loss_data = get_xp().sum(token_losses) / denominator
    else:
        token_losses = get_xp().where(loss_mask > 0, token_losses, 0.0)
        loss_data = get_xp().sum(token_losses * loss_mask) / denominator

    return Tensor(
        loss_data,
        parents=(logits,),
        op="sparse_cross_entropy",
        indices=indices,
        loss_mask=loss_mask,
        # Softmax of the logits, which backward needs.
        cache=exps / exp_sum if is_grad_enabled() else None,
    )
