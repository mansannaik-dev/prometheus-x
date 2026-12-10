import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

CALIBRATION_FILE = OUTPUT_DIR / "all_calibration_spatial_region_statistics.csv"
TEST_FILE = OUTPUT_DIR / "all_normal_test_spatial_comparison.csv"
OUTPUT_FILE = OUTPUT_DIR / "ring_absolute_difference_bootstrap.csv"

METRICS = ["mean", "median", "p90", "p95"]
ITERATIONS = 10000
SEED = 42

calibration = defaultdict(list)
test = defaultdict(list)

with CALIBRATION_FILE.open("r", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        if row["region"] == "ring":
            for metric in METRICS:
                calibration[metric].append(
                    float(row[f"{metric}_distance"])
                )

with TEST_FILE.open("r", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        if row["region"] == "ring" and row["metric"] in METRICS:
            test[row["metric"]].append(float(row["test_value"]))

for metric in METRICS:
    if len(calibration[metric]) != 42:
        raise ValueError(f"Expected 42 calibration values for {metric}")

    if len(test[metric]) != 20:
        raise ValueError(f"Expected 20 test values for {metric}")

rng = np.random.default_rng(SEED)
records = []

print("=" * 90)
print("PROMETHEUS-X | RING ABSOLUTE DIFFERENCE BOOTSTRAP")
print("=" * 90)

for metric in METRICS:
    cal = np.asarray(calibration[metric], dtype=float)
    tst = np.asarray(test[metric], dtype=float)

    observed_mean_difference = float(np.mean(tst) - np.mean(cal))
    observed_median_difference = float(np.median(tst) - np.median(cal))

    mean_differences = np.empty(ITERATIONS)
    median_differences = np.empty(ITERATIONS)

    for i in range(ITERATIONS):
        sampled_test = rng.choice(tst, size=len(tst), replace=True)
        sampled_cal = rng.choice(cal, size=len(cal), replace=True)

        mean_differences[i] = (
            np.mean(sampled_test) - np.mean(sampled_cal)
        )

        median_differences[i] = (
            np.median(sampled_test) - np.median(sampled_cal)
        )

    mean_ci = np.percentile(mean_differences, [2.5, 97.5])
    median_ci = np.percentile(median_differences, [2.5, 97.5])

    calibration_mean = float(np.mean(cal))
    calibration_median = float(np.median(cal))

    mean_increase_pct = (
        observed_mean_difference / calibration_mean * 100
        if calibration_mean != 0 else float("nan")
    )

    median_increase_pct = (
        observed_median_difference / calibration_median * 100
        if calibration_median != 0 else float("nan")
    )

    records.append({
        "region": "ring",
        "metric": metric,
        "calibration_mean": calibration_mean,
        "test_mean": float(np.mean(tst)),
        "mean_difference": observed_mean_difference,
        "mean_difference_ci_lower": float(mean_ci[0]),
        "mean_difference_ci_upper": float(mean_ci[1]),
        "mean_percentage_increase": mean_increase_pct,
        "calibration_median": calibration_median,
        "test_median": float(np.median(tst)),
        "median_difference": observed_median_difference,
        "median_difference_ci_lower": float(median_ci[0]),
        "median_difference_ci_upper": float(median_ci[1]),
        "median_percentage_increase": median_increase_pct
    })

    print(f"\n{metric.upper()}")
    print(f"  Mean difference:   {observed_mean_difference:.8f}")
    print(f"  Mean 95% CI:       [{mean_ci[0]:.8f}, {mean_ci[1]:.8f}]")
    print(f"  Mean increase:    {mean_increase_pct:.2f}%")
    print(f"  Median difference:{observed_median_difference:.8f}")
    print(f"  Median 95% CI:    [{median_ci[0]:.8f}, {median_ci[1]:.8f}]")
    print(f"  Median increase:  {median_increase_pct:.2f}%")

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print("\n" + "=" * 90)
print("ANALYSIS COMPLETED")
print("=" * 90)
print(f"Output: {OUTPUT_FILE}")
