import numpy as np
import cupy as cp

print("CuPy wersja:", cp.__version__)
print("GPU:", cp.cuda.Device(0).use() or "nie widzi")

# Test 1: prosta macierz
a = cp.array([[1.0, 2.0], [3.0, 4.0]], dtype=cp.float32)
b = cp.array([[5.0, 6.0], [7.0, 8.0]], dtype=cp.float32)
c = a @ b
print("Wynik @:\n", cp.asnumpy(c))

# Test 2: softmax (Twoja operacja)
x = cp.random.randn(4, 8).astype(cp.float32)
e = cp.exp(x - x.max(axis=-1, keepdims=True))
s = e / e.sum(axis=-1, keepdims=True)
print("Softmax shape:", s.shape)
print("Suma po softmax (powinno być ~1):", cp.asnumpy(s.sum(axis=-1)))

# Test 3: porównanie czasu CPU vs GPU (matmul 512x512)
import time

size = 512
cpu_a = np.random.randn(size, size).astype(np.float32)
cpu_b = np.random.randn(size, size).astype(np.float32)
gpu_a = cp.asarray(cpu_a)
gpu_b = cp.asarray(cpu_b)

# rozgrzewka
_ = cpu_a @ cpu_b
_ = gpu_a @ gpu_b
cp.cuda.Stream.null.synchronize()

t0 = time.perf_counter()
for _ in range(10):
    _ = cpu_a @ cpu_b
cpu_time = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(10):
    _ = gpu_a @ gpu_b
cp.cuda.Stream.null.synchronize()
gpu_time = time.perf_counter() - t0

print(f"CPU (10x 512x512 @): {cpu_time:.4f}s")
print(f"GPU (10x 512x512 @): {gpu_time:.4f}s")
print(f"Przyspieszenie: {cpu_time/gpu_time:.2f}x")