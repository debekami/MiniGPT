from minigpt.autograd.xp import set_gpu, get_xp

set_gpu(True)

import numpy as np

from minigpt.autograd.tensor import Tensor


def main():
    print("xp:", get_xp().__name__)
    print()

    a = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    b = Tensor(np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32))
    c = a @ b
    print("Test 1: @")
    print("  c.data:", c.data)
    print("  type(c.data):", type(c.data))
    print("  oczekiwane: [[19. 22.] [43. 50.]]")
    print()

    x = Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    s = x.softmax()
    print("Test 2: softmax")
    print("  s.data:", s.data)
    print("  suma:", float(s.data.sum()))
    print("  oczekiwana suma: ~1.0")
    print()

    g = Tensor(np.array([-1.0, 0.0, 1.0], dtype=np.float32))
    r = g.gelu()
    print("Test 3: gelu")
    print("  r.data:", r.data)
    print()

    a2 = Tensor(np.array([1.0, 2.0], dtype=np.float32))
    b2 = Tensor(np.array([3.0, 4.0], dtype=np.float32))
    c2 = a2 * b2
    c2.backward()
    print("Test 4: backward")
    print("  a2.grad:", a2.grad)
    print("  b2.grad:", b2.grad)
    print("  type(a2.grad):", type(a2.grad))
    print("  oczekiwane: a2.grad=[3. 4.], b2.grad=[1. 2.]")
    print()

    w = Tensor(np.array([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]], dtype=np.float32))
    g2 = w.gather(np.array([0, 2]))
    print("Test 5: gather")
    print("  g2.data:", g2.data)
    print("  oczekiwane: [[10. 11.] [30. 31.]]")
    print()

    print("=" * 50)
    if type(c.data).__name__ == "ndarray" and get_xp().__name__ == "cupy":
        print("SUKCES: Tensor działa na GPU (cupy.ndarray).")
    else:
        print("PORAŻKA: Tensor NIE działa na GPU.")


if __name__ == "__main__":
    main()