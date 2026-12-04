import numpy as np

from minigpt.autograd.xp import get_xp
xp = get_xp()

from minigpt.autograd.tensor import Tensor


def cross_entropy(logits: Tensor, targets: Tensor):
    log_probs = logits.log_softmax()
    
    mul = log_probs * targets
    
    total = mul.sum(axis=-1)
    total = -total
    
    return total.mean()

def sparse_cross_entropy(
    logits: Tensor,
    targets: np.ndarray,
    mask=None,
):
    indices = xp.asarray(targets, dtype=xp.int64)
    if indices.shape != logits.data.shape[:-1]:
        raise ValueError("Invalid targets shape")
    if indices.size == 0:
        raise ValueError("Targets cannot be empty")

    maximum = xp.max(logits.data, axis=-1, keepdims=True)
    shifted = logits.data - maximum
    log_normalizer = xp.log(
        xp.sum(xp.exp(shifted), axis=-1, keepdims=True)
    ) + maximum
    target_logits = xp.take_along_axis(
        logits.data,
        indices[..., None],
        axis=-1
    )
    token_losses = (log_normalizer - target_logits).squeeze(axis=-1)
    loss_mask = None
    if mask is None:
        denominator = indices.size
        loss_data = xp.sum(token_losses) / denominator
    else:
        loss_mask = xp.asarray(mask, dtype=xp.float32)
        if loss_mask.shape != indices.shape:
            raise ValueError("Invalid loss mask shape")
        denominator = xp.sum(loss_mask)
        loss_data = xp.sum(token_losses * loss_mask) / denominator

    return Tensor(
        loss_data,
        parents=(logits,),
        op="sparse_cross_entropy",
        indices=indices,
        loss_mask=loss_mask,
    )
