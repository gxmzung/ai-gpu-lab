
import torch
import statistics

SIZE = 2048
WARMUP = 10
REPEAT = 100

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")

base = torch.randn(SIZE, SIZE, device="cuda")
reference = base @ base

for dtype in [torch.float32, torch.float16, torch.bfloat16]:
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

    error = (
        torch.linalg.vector_norm(out.float() - reference)
        / torch.linalg.vector_norm(reference)
    ).item()

    print(f"\nPrecision: {dtype}")
    print(f"Mean: {statistics.mean(times):.4f} ms")
    print(f"Median: {statistics.median(times):.4f} ms")
    print(f"Relative Error: {error:.6f}")
    print(f"Tensor Memory: {a.nbytes / 1024**2:.2f} MB")
    print(f"Finite: {torch.isfinite(out).all().item()}")
