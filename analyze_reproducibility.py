
import pandas as pd
from pathlib import Path

files = sorted(
    Path("results/reproducibility").glob("trial_*.csv")
)

if len(files) != 5:
    raise RuntimeError("Expected 5 trial files")

frames = []

for i, file in enumerate(files, 1):
    df = pd.read_csv(file)
    df["trial"] = i
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

summary = data.groupby(
    ["size", "dtype"]
)["mean_ms"].agg(
    ["mean", "std", "min", "max", "count"]
).reset_index()

summary["cv_percent"] = (
    summary["std"] / summary["mean"] * 100
)

summary["status"] = summary["cv_percent"].apply(
    lambda x: "PASS" if x <= 5
    else "WARN" if x <= 10
    else "RETEST"
)

print(summary.to_string(index=False))

summary.to_csv(
    "results/reproducibility_summary.csv",
    index=False
)

print("\nReproducibility Analysis Complete")
