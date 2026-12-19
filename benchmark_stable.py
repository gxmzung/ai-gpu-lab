
import torch
import statistics
import random
import csv
from pathlib import Path

SIZES = [256, 512, 1024, 2048, 4096]

DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16
]

WARMUP = 30
BATCH = 50
TRIALS = 5

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")

rng = random.Random(42)

conditions = [
    (size, dtype)
    for size in SIZES
    for dtype in DTYPES
]

results = []

# GPU 사전 부하
warm = torch.randn(2048, 2048, device="cuda")

for _ in range(100):
    warm @ warm

torch.cuda.synchronize()
del warm

for trial in range(1, TRIALS + 1):

    order = conditions.copy()
    rng.shuffle(order)

    print(f"\nTrial {trial}/{TRIALS}")

    for size, dtype in order:

        a = torch.randn(
            size, size,
            device="cuda",
            dtype=dtype
        )

        out = torch.empty_like(a)

        for _ in range(WARMUP):
            torch.mm(a, a, out=out)

        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        for _ in range(BATCH):
            torch.mm(a, a, out=out)

        end.record()
        end.synchronize()

        mean_ms = start.elapsed_time(end) / BATCH

        results.append({
            "trial": trial,
            "size": size,
            "dtype": str(dtype),
            "mean_ms": mean_ms
        })

        print(
            f"{size:5d} | "
            f"{str(dtype):16s} | "
            f"{mean_ms:.4f} ms"
        )

        del a, out

Path("results").mkdir(exist_ok=True)

with open(
    "results/benchmark_stable.csv",
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\n===== Reproducibility Summary =====")

for size, dtype in conditions:

    values = [
        r["mean_ms"]
        for r in results
        if r["size"] == size
        and r["dtype"] == str(dtype)
    ]

    mean = statistics.mean(values)
    cv = statistics.stdev(values) / mean * 100

    status = (
        "PASS" if cv <= 5
        else "WARN" if cv <= 10
        else "RETEST"
    )

    print(
        f"{size:5d} | "
        f"{str(dtype):16s} | "
        f"Mean: {mean:.4f} ms | "
        f"CV: {cv:.2f}% | {status}"
    )

print("\nBenchmark Complete")
