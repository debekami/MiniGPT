import time
import numpy as np
from minigpt.autograd.xp import set_gpu, get_xp

def benchmark_matmul(size, xp, iterations=100):
    a = xp.random.randn(size, size).astype(xp.float32)
    b = xp.random.randn(size, size).astype(xp.float32)
    
    # Rozgrzewka
    for _ in range(10):
        _ = a @ b
    if xp.__name__ == "cupy":
        xp.cuda.Stream.null.synchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        _ = a @ b
    if xp.__name__ == "cupy":
        xp.cuda.Stream.null.synchronize()
    end = time.perf_counter()
    
    return (end - start) / iterations

def main():
    print("Benchmark: Operacje macierzowe (MatMul)")
    print("-" * 65)
    print(f"{'Rozmiar':<10} | {'CPU (ms)':<12} | {'GPU (ms)':<12} | {'Przyspieszenie':<15}")
    print("-" * 65)

    sizes = [32, 64, 128, 256, 512, 1024, 2048]

    for size in sizes:
        # Test CPU
        set_gpu(False)
        xp_cpu = get_xp()
        time_cpu = benchmark_matmul(size, xp_cpu, iterations=20)
        
        # Test GPU
        set_gpu(True)
        xp_gpu = get_xp()
        time_gpu = benchmark_matmul(size, xp_gpu, iterations=100)
        
        speedup = time_cpu / time_gpu if time_gpu > 0 else 0
        
        cpu_ms = time_cpu * 1000
        gpu_ms = time_gpu * 1000
        
        print(f"{size}x{size:<5} | {cpu_ms:>10.3f} | {gpu_ms:>10.3f} | {speedup:>13.2f}x")

    print("-" * 65)
    print("Wniosek: Jeśli GPU jest szybsze dopiero przy dużych rozmiarach,")
    print("to znaczy, że przy Twoim małym modelu narzut na uruchomienie kernela")
    print("(kernel launch overhead) przewyższa zysk z obliczeń.")

if __name__ == "__main__":
    main()