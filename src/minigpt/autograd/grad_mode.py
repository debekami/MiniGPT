from contextlib import contextmanager

_grad_enabled = True


def is_grad_enabled():
    return _grad_enabled


@contextmanager
def no_grad():
    global _grad_enabled

    previous = _grad_enabled

    _grad_enabled = False

    try:
        yield
    finally:
        _grad_enabled = previous