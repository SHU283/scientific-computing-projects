"""Check field copies independently on the same idle GPU. Requires CUDA runtime."""
import ctypes as c
import random
import statistics as st
from time import perf_counter_ns

rt = c.CDLL("libcudart.so")
ptr = c.c_void_p

def cuda(fn, *args):
    rc = getattr(rt, fn)(*args)
    if rc:
        raise RuntimeError(f"{fn} failed with CUDA status {rc}")

def measure(n):
    size = n*n*32
    device, pinned = ptr(), ptr()
    cuda("cudaMalloc", c.byref(device), c.c_size_t(size))
    cuda("cudaMallocHost", c.byref(pinned), c.c_size_t(2*size))
    host = c.create_string_buffer(2*size)
    normal = ptr(c.addressof(host))
    for p in (normal, pinned):
        c.memset(p, 19, size)
        c.memset(ptr(p.value+size), 0, size)
    modes = ["pageable", "registered", "pinned"]
    results = {m: [] for m in modes}
    rng = random.Random(20261208)
    for i in range(-5, 10):
        rng.shuffle(modes)
        for mode in modes:
            src = pinned if mode == "pinned" else normal
            dst = ptr(src.value+size)
            c.memset(dst, 0, size)
            start = perf_counter_ns()
            if mode == "registered":
                cuda("cudaHostRegister", src, c.c_size_t(2*size), 0)
            begin = perf_counter_ns()
            cuda("cudaMemcpy", device, src, c.c_size_t(size), 1)
            cuda("cudaDeviceSynchronize")
            mid = perf_counter_ns()
            cuda("cudaMemcpy", dst, device, c.c_size_t(size), 2)
            end = perf_counter_ns()
            if mode == "registered":
                cuda("cudaHostUnregister", src)
            finish = perf_counter_ns()
            if c.string_at(dst, size) != c.string_at(src, size):
                raise RuntimeError("Copy mismatch")
            times = [(mid-begin)/1e6, (end-mid)/1e6, (finish-start)/1e6]
            if i >= 0:
                results[mode].append(times)
            print(n, i, mode, *times, flush=True)
    for mode, rows in results.items():
        print("MEAN", n, mode, *map(st.mean, zip(*rows)), flush=True)
    cuda("cudaFreeHost", pinned)
    cuda("cudaFree", device)

if __name__ == "__main__":
    print("size sample mode h2d_ms d2h_ms total_ms")
    for n in (256, 600, 1024):
        measure(n)
