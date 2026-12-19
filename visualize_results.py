
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

output = Path("results/figures")
output.mkdir(parents=True, exist_ok=True)

stable = pd.read_csv(
    "results/benchmark_stable.csv"
)

memory = pd.read_csv(
    "results/memory_initial.csv"
)

summary = stable.groupby(
    ["size", "dtype"]
)["mean_ms"].agg(
    ["mean", "std"]
).reset_index()

summary["cv_percent"] = (
    summary["std"] / summary["mean"] * 100
)

summary.to_csv(
    "results/stable_summary.csv",
    index=False
)

def plot_metric(data, metric, ylabel, filename,
                logscale=False):

    fig, ax = plt.subplots(figsize=(10, 6))

    for dtype, group in data.groupby("dtype"):

        group = group.sort_values("size")

        ax.plot(
            group["size"],
            group[metric],
            marker="o",
            linewidth=2,
            label=dtype.replace("torch.", "")
        )

    ax.set_xlabel("Matrix Size")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel + " by Matrix Size")
    ax.set_xscale("log", base=2)

    if logscale:
        ax.set_yscale("log")

    if metric == "cv_percent":
        ax.axhline(
            5, linestyle="--",
            label="PASS threshold"
        )

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output / filename, dpi=200)

    plt.close(fig)

    print(f"Saved: {filename}")

plot_metric(
    summary,
    "mean",
    "Latency (ms)",
    "01_latency.png",
    True
)

plot_metric(
    summary,
    "cv_percent",
    "Coefficient of Variation (%)",
    "02_reproducibility.png"
)

plot_metric(
    memory,
    "allocated_mib",
    "Allocated Memory (MiB)",
    "03_memory.png"
)

summary["tflops"] = (
    2 * summary["size"] ** 3
    / (summary["mean"] * 1e9)
)

plot_metric(
    summary,
    "tflops",
    "Throughput (TFLOPS)",
    "04_throughput.png"
)

print("\nVisualization Complete")
