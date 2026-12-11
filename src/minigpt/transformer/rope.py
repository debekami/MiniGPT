"""Rotary position embedding (RoPE) tables.

RoPE does not add a position vector to the token. Instead it rotates the
query and the key of every head by an angle proportional to the position.
The dot product of a query at position m and a key at position n then
depends only on m - n, so attention sees relative distances, and there is
no position table to learn (or to extend for a longer context).

Pair i of a head (dimensions i and i + head_dim / 2) turns with frequency
base ** (-2i / head_dim): the first pairs turn fast (near positions), the
last ones slowly (far positions).
"""

import numpy as np

from minigpt.autograd.xp import device_id, get_xp

ROPE_BASE = 10_000.0

_TABLES = {}


def rope_tables(head_dim: int, start: int, length: int, dtype, base: float = ROPE_BASE):
    """Return (cos, sin) for positions start..start+length-1.

    Both have shape (length, head_dim // 2) and the given dtype. Tables are
    built once per device and dtype and grow when a longer one is needed.
    """
    if head_dim % 2:
        raise ValueError("RoPE needs an even head dimension")
    backend = get_xp()
    dtype = np.dtype(dtype)
    key = (backend, device_id(), head_dim, base, dtype.str)
    end = start + length
    tables = _TABLES.get(key)
    if tables is None or tables[0].shape[0] < end:
        size = max(end, 2 * tables[0].shape[0] if tables is not None else 0)
        # Computed in float64 on the CPU, then moved: the angles of far
        # positions would lose precision in float32.
        frequencies = base ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
        angles = np.outer(np.arange(size, dtype=np.float64), frequencies)
        tables = (
            backend.asarray(np.cos(angles).astype(dtype)),
            backend.asarray(np.sin(angles).astype(dtype)),
        )
        _TABLES[key] = tables
    cos, sin = tables
    return cos[start:end], sin[start:end]
