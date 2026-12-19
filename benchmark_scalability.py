
import torch
import statistics
import csv

SIZES = [256, 512, 1024, 2048, 4096]
DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16
]

WARMUP = 10
REPEAT = 100

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")

results = []

for size in SIZES:
    base = torch.randn(size, size, device="cuda")
    reference = base @ base

    for dtype in DTYPES:
        a = base.to(dtype)
        out = torch.empty_like(a)

        for _ in range(WARMUP):
            torch.mm(a, a, out=out)

        torch.cuda.synchronize()
        times = []

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        for _ in range(REPEAT):
            start.record()
            torch.mm(a, a, out=out)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))

        mean = statistics.mean(times)
        median = statistics.median(times)

        error = (
            torch.linalg.vector_norm(
                out.float() - reference
            ) / torch.linalg.vector_norm(reference)
        ).item()

        tflops = 2 * size**3 / (mean * 1e9)

        result = {
            "size": size,
            "dtype": str(dtype),
            "mean_ms": mean,
            "median_ms": median,
            "tflops": tflops,
            "relative_error": error,
            "tensor_memory_mib": a.nbytes / 1024**2,
            "finite": torch.isfinite(out).all().item()
        }

        results.append(result)

        print(
            f"{size:5d} | {str(dtype):16s} | "
            f"{mean:8.4f} ms | "
            f"{tflops:8.2f} TFLOPS | "
            f"Error: {error:.6f}"
        )

        del a, out

    del base, reference

with open("benchmark_scalability.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nBenchmark Complete")
print("Saved: benchmark_scalability.csv")
