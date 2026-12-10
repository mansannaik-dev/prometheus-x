import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

CALIBRATION_FILE = (
    OUTPUT_DIR / "all_calibration_spatial_region_statistics.csv"
)

TEST_FILE = (
    OUTPUT_DIR / "all_normal_test_spatial_comparison.csv"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "ring_bootstrap_confidence_intervals.csv"
)

REGION = "ring"
METRICS = ["mean", "median", "p90", "p95"]

BOOTSTRAP_ITERATIONS = 10000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

calibration = defaultdict(list)
test = defaultdict(list)

with CALIBRATION_FILE.open(
    "r", newline="", encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        if row["region"] != REGION:
            continue

        metric = row["metric"] if "metric" in row else None

        if metric is not None:
            raise ValueError(
                "Unexpected calibration format. "
                "Expected metric columns such as mean_distance."
            )

        for name in METRICS:
            calibration[name].append(
                float(row[f"{name}_distance"])
            )


with TEST_FILE.open(
    "r", newline="", encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        if row["region"] == REGION and row["metric"] in METRICS:
            test[row["metric"]].append(
                float(row["test_value"])
            )


# --------------------------------------------------
# VALIDATE SAMPLE SIZES
# --------------------------------------------------

for metric in METRICS:
    if len(calibration[metric]) != 42:
        raise ValueError(
            f"{metric}: expected 42 calibration images, "
            f"found {len(calibration[metric])}"
        )

    if len(test[metric]) != 20:
        raise ValueError(
            f"{metric}: expected 20 test images, "
            f"found {len(test[metric])}"
        )


# --------------------------------------------------
# EFFECT SIZE
# --------------------------------------------------

def rank_biserial_effect(test_values, calibration_values):

    result = mannwhitneyu(
        test_values,
        calibration_values,
        alternative="two-sided",
        method="auto"
    )

    n_test = len(test_values)
    n_calibration = len(calibration_values)

    return (
        2 * float(result.statistic)
        / (n_test * n_calibration)
    ) - 1


# --------------------------------------------------
# BOOTSTRAP
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

alpha = 1 - CONFIDENCE_LEVEL

lower_percentile = 100 * (alpha / 2)
upper_percentile = 100 * (1 - alpha / 2)

records = []

print("=" * 90)
print("PROMETHEUS-X | RING REGION BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 90)

print(f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}")
print(f"Confidence level: {CONFIDENCE_LEVEL * 100:.0f}%")
print(f"Random seed: {RANDOM_SEED}")
print()

for metric in METRICS:

    cal_values = np.asarray(calibration[metric], dtype=float)
    test_values = np.asarray(test[metric], dtype=float)

    observed_effect = rank_biserial_effect(
        test_values,
        cal_values
    )

    bootstrap_effects = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=float
    )

    for iteration in range(BOOTSTRAP_ITERATIONS):

        sampled_test = rng.choice(
            test_values,
            size=len(test_values),
            replace=True
        )

        sampled_calibration = rng.choice(
            cal_values,
            size=len(cal_values),
            replace=True
        )

        bootstrap_effects[iteration] = rank_biserial_effect(
            sampled_test,
            sampled_calibration
        )

    lower_bound = float(
        np.percentile(
            bootstrap_effects,
            lower_percentile
        )
    )

    upper_bound = float(
        np.percentile(
            bootstrap_effects,
            upper_percentile
        )
    )

    bootstrap_median = float(
        np.median(bootstrap_effects)
    )

    positive_fraction = float(
        np.mean(bootstrap_effects > 0)
    )

    interval_excludes_zero = (
        lower_bound > 0 or upper_bound < 0
    )

    records.append({
        "region": REGION,
        "metric": metric,
        "n_test": len(test_values),
        "n_calibration": len(cal_values),
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "confidence_level": CONFIDENCE_LEVEL,
        "observed_rank_biserial_effect": observed_effect,
        "bootstrap_median_effect": bootstrap_median,
        "confidence_interval_lower": lower_bound,
        "confidence_interval_upper": upper_bound,
        "bootstrap_positive_effect_fraction": positive_fraction,
        "interval_excludes_zero": interval_excludes_zero
    })

    print(f"Metric: {metric.upper()}")
    print(f"  Observed effect:       {observed_effect:.4f}")
    print(f"  Bootstrap median:      {bootstrap_median:.4f}")
    print(
        f"  95% confidence interval: "
        f"[{lower_bound:.4f}, {upper_bound:.4f}]"
    )
    print(
        f"  Positive effect fraction: "
        f"{positive_fraction * 100:.2f}%"
    )
    print(
        f"  Interval excludes zero: "
        f"{interval_excludes_zero}"
    )
    print()


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

with OUTPUT_FILE.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(records)


print("=" * 90)
print("BOOTSTRAP ANALYSIS COMPLETED")
print("=" * 90)
print(f"Output: {OUTPUT_FILE}")
