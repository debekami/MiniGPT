import numpy as np
try :
    import cupy as cp
except ImportError:
    cp = None


_USE_GPU = False


def is_gpu() -> bool:
    return _USE_GPU
    


def gpu_available() -> bool:
    if cp is None:
        return False

    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def set_gpu(use_gpu: bool) -> None:
    global _USE_GPU

    if use_gpu and not gpu_available():
        raise RuntimeError("GPU requested but CuPy/CUDA not available")

    _USE_GPU = use_gpu


def get_xp():
    if _USE_GPU and cp is not None:
        return cp
    return np