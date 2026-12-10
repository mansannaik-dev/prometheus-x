import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

CALIBRATION_FILE = OUTPUT_DIR / "all_calibration_spatial_region_statistics.csv"
TEST_FILE = OUTPUT_DIR / "all_normal_test_spatial_comparison.csv"

IMAGE_OUTPUT = OUTPUT_DIR / "spatial_image_consistency.csv"
IMAGE_SUMMARY_OUTPUT = OUTPUT_DIR / "spatial_image_consistency_summary.csv"
LOO_DETAIL_OUTPUT = OUTPUT_DIR / "spatial_leave_one_out_results.csv"
LOO_SUMMARY_OUTPUT = OUTPUT_DIR / "spatial_leave_one_out_summary.csv"

REGIONS = ["centre", "ring", "outer"]
METRICS = ["mean", "median", "p90", "p95", "maximum"]

# --------------------------------------------------
# LOAD CALIBRATION DATA
# --------------------------------------------------

calibration = defaultdict(list)
calibration_images = set()

with CALIBRATION_FILE.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image = row["image"]
        region = row["region"]

        calibration_images.add(image)

        for metric in METRICS:
            value = float(row[f"{metric}_distance"])
            calibration[(region, metric)].append((image, value))

calibration_images = sorted(calibration_images)

if len(calibration_images) != 42:
    raise ValueError(
        f"Expected 42 calibration images, found {len(calibration_images)}"
    )

for key, values in calibration.items():
    if len(values) != 42:
        raise ValueError(f"Expected 42 values for {key}, found {len(values)}")


# --------------------------------------------------
# LOAD NORMAL TEST DATA
# --------------------------------------------------

test_values = defaultdict(list)
test_image_values = defaultdict(dict)
test_percentiles = defaultdict(dict)
test_upper_tails = defaultdict(dict)

with TEST_FILE.open("r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image = row["image"]
        region = row["region"]
        metric = row["metric"]

        value = float(row["test_value"])
        percentile = float(row["percentile_rank"])
        upper_tail = float(row["empirical_upper_tail"])

        key = (region, metric)

        test_values[key].append(value)
        test_image_values[key][image] = value
        test_percentiles[key][image] = percentile
        test_upper_tails[key][image] = upper_tail

test_images = sorted({
    image
    for values in test_image_values.values()
    for image in values
})

if len(test_images) != 20:
    raise ValueError(
        f"Expected 20 normal test images, found {len(test_images)}"
    )

for region in REGIONS:
    for metric in METRICS:
        key = (region, metric)

        if len(test_values[key]) != 20:
            raise ValueError(
                f"Expected 20 test values for {key}, "
                f"found {len(test_values[key])}"
            )


# --------------------------------------------------
# HELPER: MANN-WHITNEY TESTS + FDR CORRECTION
# --------------------------------------------------

def calculate_comparisons(calibration_override=None):
    records = []

    for region in REGIONS:
        for metric in METRICS:
            key = (region, metric)

            if calibration_override is None:
                cal_values = [
                    value for _, value in calibration[key]
                ]
            else:
                cal_values = calibration_override[key]

            normal_test_values = test_values[key]

            result = mannwhitneyu(
                normal_test_values,
                cal_values,
                alternative="two-sided",
                method="auto"
            )

            n_test = len(normal_test_values)
            n_calibration = len(cal_values)

            effect = (
                (2 * float(result.statistic))
                / (n_test * n_calibration)
            ) - 1

            records.append({
                "region": region,
                "metric": metric,
                "n_test": n_test,
                "n_calibration": n_calibration,
                "u_statistic": float(result.statistic),
                "p_value": float(result.pvalue),
                "effect": effect,
                "direction": (
                    "TEST HIGHER" if effect > 0
                    else "TEST LOWER" if effect < 0
                    else "NO DIRECTION"
                )
            })

    adjusted = multipletests(
        [record["p_value"] for record in records],
        alpha=0.05,
        method="fdr_bh"
    )

    for index, record in enumerate(records):
        record["adjusted_p_value"] = float(adjusted[1][index])
        record["significant"] = bool(adjusted[0][index])

    return records


# --------------------------------------------------
# PART 1: IMAGE-LEVEL CONSISTENCY
# --------------------------------------------------

print("=" * 90)
print("PROMETHEUS-X | IMAGE-LEVEL SPATIAL CONSISTENCY")
print("=" * 90)

image_records = []

for image in test_images:
    ring_percentiles = []
    ring_upper_tails = []

    record = {"image": image}

    for metric in ["mean", "median", "p90", "p95"]:
        key = ("ring", metric)

        percentile = test_percentiles[key][image]
        upper_tail = test_upper_tails[key][image]

        record[f"ring_{metric}_percentile"] = percentile
        record[f"ring_{metric}_upper_tail"] = upper_tail

        ring_percentiles.append(percentile)
        ring_upper_tails.append(upper_tail)

    record["ring_metrics_above_50th"] = sum(
        value > 50 for value in ring_percentiles
    )

    record["ring_metrics_above_75th"] = sum(
        value > 75 for value in ring_percentiles
    )

    record["ring_metrics_above_90th"] = sum(
        value > 90 for value in ring_percentiles
    )

    record["ring_metrics_upper_tail_at_most_10pct"] = sum(
        value <= 0.10 for value in ring_upper_tails
    )

    record["ring_metrics_upper_tail_at_most_5pct"] = sum(
        value <= 0.05 for value in ring_upper_tails
    )

    image_records.append(record)


image_fields = list(image_records[0].keys())

with IMAGE_OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=image_fields)
    writer.writeheader()
    writer.writerows(image_records)


# --------------------------------------------------
# PART 2: IMAGE-LEVEL AGGREGATE SUMMARY
# --------------------------------------------------

summary_records = []

for region in REGIONS:
    for metric in METRICS:
        key = (region, metric)

        percentiles = [
            test_percentiles[key][image]
            for image in test_images
        ]

        upper_tails = [
            test_upper_tails[key][image]
            for image in test_images
        ]

        values = [
            test_image_values[key][image]
            for image in test_images
        ]

        summary_records.append({
            "region": region,
            "metric": metric,
            "test_image_count": len(values),
            "mean_test_value": float(np.mean(values)),
            "median_test_value": float(np.median(values)),
            "mean_percentile_rank": float(np.mean(percentiles)),
            "median_percentile_rank": float(np.median(percentiles)),
            "images_above_50th_percentile": sum(
                value > 50 for value in percentiles
            ),
            "images_above_75th_percentile": sum(
                value > 75 for value in percentiles
            ),
            "images_above_90th_percentile": sum(
                value > 90 for value in percentiles
            ),
            "images_upper_tail_at_most_10pct": sum(
                value <= 0.10 for value in upper_tails
            ),
            "images_upper_tail_at_most_5pct": sum(
                value <= 0.05 for value in upper_tails
            )
        })


with IMAGE_SUMMARY_OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(summary_records[0].keys())
    )
    writer.writeheader()
    writer.writerows(summary_records)


# --------------------------------------------------
# PART 3: FULL CALIBRATION BASELINE
# --------------------------------------------------

baseline_records = calculate_comparisons()

baseline_lookup = {
    (record["region"], record["metric"]): record
    for record in baseline_records
}


# --------------------------------------------------
# PART 4: LEAVE-ONE-CALIBRATION-IMAGE-OUT TEST
# --------------------------------------------------

print()
print("=" * 90)
print("LEAVE-ONE-CALIBRATION-IMAGE-OUT SENSITIVITY ANALYSIS")
print("=" * 90)

loo_records = []

for excluded_image in calibration_images:

    reduced_calibration = {}

    for region in REGIONS:
        for metric in METRICS:
            key = (region, metric)

            reduced_calibration[key] = [
                value
                for image, value in calibration[key]
                if image != excluded_image
            ]

            if len(reduced_calibration[key]) != 41:
                raise ValueError(
                    f"Expected 41 remaining values for {key}"
                )

    iteration_records = calculate_comparisons(
        calibration_override=reduced_calibration
    )

    for record in iteration_records:
        baseline = baseline_lookup[
            (record["region"], record["metric"])
        ]

        loo_records.append({
            "excluded_calibration_image": excluded_image,
            "region": record["region"],
            "metric": record["metric"],
            "n_test": record["n_test"],
            "n_calibration": record["n_calibration"],
            "p_value": record["p_value"],
            "adjusted_p_value": record["adjusted_p_value"],
            "effect": record["effect"],
            "direction": record["direction"],
            "significant": record["significant"],
            "baseline_adjusted_p_value": baseline["adjusted_p_value"],
            "baseline_effect": baseline["effect"],
            "baseline_significant": baseline["significant"]
        })


with LOO_DETAIL_OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(loo_records[0].keys())
    )
    writer.writeheader()
    writer.writerows(loo_records)


# --------------------------------------------------
# PART 5: LEAVE-ONE-OUT SUMMARY
# --------------------------------------------------

loo_summary = []

for region in REGIONS:
    for metric in METRICS:

        selected = [
            row for row in loo_records
            if row["region"] == region
            and row["metric"] == metric
        ]

        adjusted_p_values = [
            row["adjusted_p_value"] for row in selected
        ]

        effects = [
            row["effect"] for row in selected
        ]

        significant_count = sum(
            row["significant"] for row in selected
        )

        positive_count = sum(
            row["effect"] > 0 for row in selected
        )

        negative_count = sum(
            row["effect"] < 0 for row in selected
        )

        baseline = baseline_lookup[(region, metric)]

        loo_summary.append({
            "region": region,
            "metric": metric,
            "loo_iterations": len(selected),
            "baseline_adjusted_p_value": baseline["adjusted_p_value"],
            "baseline_effect": baseline["effect"],
            "baseline_significant": baseline["significant"],
            "significant_loo_iterations": significant_count,
            "significance_stability_percent": (
                100 * significant_count / len(selected)
            ),
            "positive_effect_iterations": positive_count,
            "negative_effect_iterations": negative_count,
            "minimum_adjusted_p_value": min(adjusted_p_values),
            "median_adjusted_p_value": float(
                np.median(adjusted_p_values)
            ),
            "maximum_adjusted_p_value": max(adjusted_p_values),
            "minimum_effect": min(effects),
            "median_effect": float(np.median(effects)),
            "maximum_effect": max(effects)
        })


with LOO_SUMMARY_OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(loo_summary[0].keys())
    )
    writer.writeheader()
    writer.writerows(loo_summary)


# --------------------------------------------------
# PART 6: PRINT IMPORTANT RESULTS
# --------------------------------------------------

print()
print("IMAGE-LEVEL RING CONSISTENCY")
print("-" * 90)

for metric in ["mean", "median", "p90", "p95"]:
    key = ("ring", metric)

    percentiles = [
        test_percentiles[key][image]
        for image in test_images
    ]

    upper_tails = [
        test_upper_tails[key][image]
        for image in test_images
    ]

    print(
        f"{metric:<10} "
        f">50th: {sum(v > 50 for v in percentiles):2d}/20 | "
        f">75th: {sum(v > 75 for v in percentiles):2d}/20 | "
        f">90th: {sum(v > 90 for v in percentiles):2d}/20 | "
        f"upper-tail <=0.05: {sum(v <= 0.05 for v in upper_tails):2d}/20"
    )


print()
print("LEAVE-ONE-OUT SIGNIFICANCE STABILITY")
print("-" * 90)

for record in loo_summary:
    print(
        f"{record['region']:<7} "
        f"{record['metric']:<8} "
        f"significant: "
        f"{record['significant_loo_iterations']:2d}/42 "
        f"({record['significance_stability_percent']:5.1f}%) | "
        f"median adjusted p: "
        f"{record['median_adjusted_p_value']:.6f} | "
        f"effect range: "
        f"{record['minimum_effect']:.4f} to "
        f"{record['maximum_effect']:.4f}"
    )


print()
print("=" * 90)
print("ANALYSIS COMPLETED")
print("=" * 90)

print(f"Calibration images: {len(calibration_images)}")
print(f"Normal test images: {len(test_images)}")
print(f"Leave-one-out iterations: {len(calibration_images)}")
print(f"Leave-one-out statistical rows: {len(loo_records)}")

print()
print("OUTPUT FILES:")
print(IMAGE_OUTPUT)
print(IMAGE_SUMMARY_OUTPUT)
print(LOO_DETAIL_OUTPUT)
print(LOO_SUMMARY_OUTPUT)
