
import torch
import gc
import csv

SIZES = [256, 512, 1024, 2048, 4096]
DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16
]

MIB = 1024 ** 2
results = []

for size in SIZES:
    for dtype in DTYPES:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        a = torch.randn(
            size, size,
            device="cuda",
            dtype=dtype
        )

        b = torch.randn_like(a)
        c = a @ b

        torch.cuda.synchronize()

        allocated = (
            torch.cuda.memory_allocated() - baseline
        ) / MIB

        peak = (
            torch.cuda.max_memory_allocated() - baseline
        ) / MIB

        reserved = (
            torch.cuda.memory_reserved() / MIB
        )

        theoretical = (
            a.nbytes + b.nbytes + c.nbytes
        ) / MIB

        result = {
            "size": size,
            "dtype": str(dtype),
            "theoretical_mib": theoretical,
            "allocated_mib": allocated,
            "peak_mib": peak,
            "reserved_mib": reserved
        }

        results.append(result)

        print(
            f"{size:5d} | {str(dtype):16s} | "
            f"Theory: {theoretical:8.2f} MiB | "
            f"Allocated: {allocated:8.2f} MiB | "
            f"Peak: {peak:8.2f} MiB | "
            f"Reserved: {reserved:8.2f} MiB"
        )

        del a, b, c

with open(
    "benchmark_memory.csv", "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nMemory Benchmark Complete")
print("Saved: benchmark_memory.csv")
