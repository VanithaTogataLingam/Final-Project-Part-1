"""
hpc_data_movement_demo.py

Demonstrates performance impact of data-layout and optimization techniques:
 - Python list loop (naive)
 - NumPy vectorized operations (contiguous arrays, C-optimized)
 - Numba JIT compiled loop (optional, compiles to machine code)

Usage:
    python hpc_data_movement_demo.py

Outputs timing measurements and relative speedups.

Caveats:
 - Timings vary by CPU, memory, and system load.
 - Numba compilation includes a first-call compilation overhead; we run twice
   to separate compile-time from steady-state time.
"""

import time
import sys
import platform
import math

import numpy as np

# Numba is optional. We'll attempt to import it and set a flag.
try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

# psutil provides memory info (optional)
try:
    import psutil
    PSUTIL_AVAILABLE = True
except Exception:
    PSUTIL_AVAILABLE = False

# --------------------------
# Kernel definition:
# A compute-heavy elementwise kernel to emulate HPC numeric work:
# Given arrays a, b compute:
#    out[i] = sin(a[i]) * exp(b[i]) + dot(a[i-1:i+2], weights)
# We keep it simple but non-trivial to ensure CPU & memory work.
# --------------------------

def python_list_kernel(a_list, b_list, weights):
    """
    Naive Python implementation using lists and explicit loops.
    This suffers from:
      - Python interpreter overhead per loop/operation
      - Non-contiguous memory layout for list of Python objects
      - Poor vectorization / SIMD use
    Returns a new Python list with results.
    """
    n = len(a_list)
    out = [0.0] * n
    w0, w1, w2 = weights
    for i in range(n):
        ai = a_list[i]
        bi = b_list[i]
        # neighbors with boundary checks
        left = a_list[i-1] if i-1 >= 0 else 0.0
        right = a_list[i+1] if i+1 < n else 0.0
        # math.* functions are sometimes slightly faster than np.* for scalars
        out[i] = math.sin(ai) * math.exp(bi) + (left*w0 + ai*w1 + right*w2)
    return out

def numpy_vectorized_kernel(a_np, b_np, weights):
    """
    NumPy vectorized implementation using contiguous arrays (np.ndarray).
    Advantages:
      - Underlying loops executed in optimized C (BLAS/LLVM/C implementations)
      - Better memory locality (contiguous buffers)
      - Enables SIMD and other CPU optimizations automatically
    We implement the same kernel using vectorized operations and a manual shift
    to create left/right neighbor arrays.
    """
    # elementwise part: sin(a) * exp(b)
    part1 = np.sin(a_np) * np.exp(b_np)

    # neighbor weighted sum:
    w0, w1, w2 = weights
    # create left and right shifted arrays; use zeros for boundary
    left = np.concatenate(([0.0], a_np[:-1]))
    right = np.concatenate((a_np[1:], [0.0]))
    part2 = left * w0 + a_np * w1 + right * w2

    return part1 + part2

if NUMBA_AVAILABLE:
    @njit  # no python overhead in the inner loop once compiled
    def numba_kernel(a_np, b_np, weights):
        n = a_np.shape[0]
        out = np.empty(n, dtype=np.float64)
        w0, w1, w2 = weights
        for i in range(n):
            ai = a_np[i]
            bi = b_np[i]
            left = a_np[i-1] if i-1 >= 0 else 0.0
            right = a_np[i+1] if i+1 < n else 0.0
            # Use math-like operations; Numba compiles these to fast machine code
            out[i] = np.sin(ai) * np.exp(bi) + (left*w0 + ai*w1 + right*w2)
        return out

# --------------------------
# Helper functions: setup data, timings, memory reporting
# --------------------------
def allocate_data(n, dtype=np.float64, seed=42):
    """
    Creates two contiguous NumPy arrays of length n and returns:
      - a_list, b_list: Python lists (converted)
      - a_np, b_np: NumPy ndarrays (contiguous)
    The arrays are filled with pseudo-random numbers for a reproducible test.
    """
    rng = np.random.default_rng(seed)
    a_np = rng.standard_normal(n, dtype=dtype)
    b_np = rng.standard_normal(n, dtype=dtype)
    # Force contiguous arrays
    a_np = np.ascontiguousarray(a_np)
    b_np = np.ascontiguousarray(b_np)
    # Python lists (will contain Python floats, non-contiguous)
    a_list = a_np.tolist()
    b_list = b_np.tolist()
    return a_list, b_list, a_np, b_np

def mem_info():
    if PSUTIL_AVAILABLE:
        proc = psutil.Process()
        mem = proc.memory_info().rss / (1024**2)  # MB
        return f"{mem:.1f} MB"
    else:
        return "psutil not installed"

def time_function(fn, *args, repeat=3, warmup=1):
    """
    Simple timing wrapper: optionally runs warmup to mitigate startup jitter.
    Returns best time (to be more representative).
    """
    # warmup runs
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return min(times)

# --------------------------
# Main demo runner
# --------------------------
def main():
    print("HPC Data Movement & Vectorization Demo")
    print(f"Python version: {platform.python_version()}, Numba available: {NUMBA_AVAILABLE}")
    n = 2_000_00  # example size (200k) - adjust up to your machine capability
    print(f"Array length: {n:,}")

    weights = (0.25, 0.5, 0.25)

    print("Allocating data...")
    a_list, b_list, a_np, b_np = allocate_data(n)

    print("Memory (before compute):", mem_info())

    # 1) Python list kernel
    print("\nRunning Python list kernel (naive)...")
    t_python = time_function(python_list_kernel, a_list, b_list, weights, repeat=3, warmup=1)
    print(f"Python list kernel time: {t_python:.4f} s")

    # 2) NumPy vectorized kernel
    print("\nRunning NumPy vectorized kernel...")
    t_numpy = time_function(numpy_vectorized_kernel, a_np, b_np, weights, repeat=3, warmup=1)
    print(f"NumPy vectorized kernel time: {t_numpy:.4f} s")

    # 3) Numba kernel (if available)
    if NUMBA_AVAILABLE:
        print("\nRunning Numba JIT kernel (first call includes compile time)...")
        # first call: compile overhead included; show it separately
        t_numba_first = time_function(numba_kernel, a_np, b_np, weights, repeat=1, warmup=0)
        print(f"Numba first-call time (compile + run): {t_numba_first:.4f} s")
        # subsequent call: steady-state time
        t_numba = time_function(numba_kernel, a_np, b_np, weights, repeat=3, warmup=1)
        print(f"Numba steady-state time: {t_numba:.4f} s")
    else:
        t_numba_first = None
        t_numba = None
        print("\nNumba not available - skipping JIT benchmark. Install numba to try this variant.")

    print("\nMemory (after compute):", mem_info())

    # Summarize speedups
    print("\n--- Summary (lower is better) ---")
    print(f"Python (baseline): {t_python:.4f} s")
    print(f"NumPy vectorized  : {t_numpy:.4f} s  (speedup vs Python: {t_python / t_numpy :.2f}x)")
    if NUMBA_AVAILABLE:
        print(f"Numba steady-state : {t_numba:.4f} s  (speedup vs Python: {t_python / t_numba :.2f}x)")
        print(f"Numba first-call   : {t_numba_first:.4f} s (includes compile time)")
    print("\nNote: Results depend on hardware, CPU frequency scaling, and array size.")

if __name__ == "__main__":
    main()
