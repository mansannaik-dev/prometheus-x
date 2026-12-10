import csv
from collections import defaultdict

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

CALIBRATION_FILE = "outputs/all_calibration_spatial_region_statistics.csv"
TEST_FILE = "outputs/all_normal_test_spatial_comparison.csv"

REGIONS = ["centre", "ring", "outer"]

METRICS = {
    "mean": "mean_distance",
    "median": "median_distance",
    "p90": "p90_distance",
    "p95": "p95_distance",
    "maximum": "maximum_distance",
}

calibration_groups = defaultdict(list)
test_groups = defaultdict(list)

with open(CALIBRATION_FILE, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        calibration_groups[
            (row["region"], row["group"])
        ].append(row)

with open(TEST_FILE, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        test_groups[
            (row["region"], row["metric"])
        ].append(row)

results = []

print("=" * 115)
print("PROMETHEUS-X | MANN-WHITNEY U SPATIAL DISTRIBUTION TEST")
print("=" * 115)

for region in REGIONS:
    for metric, column in METRICS.items():

        calibration_rows = calibration_groups[
            (region, "normal_calibration")
        ]

        calibration_values = [
            float(row[column])
            for row in calibration_rows
        ]

        test_rows = test_groups[(region, metric)]

        test_values = [
            float(row["test_value"])
            for row in test_rows
        ]

        if len(calibration_values) != 42 or len(test_values) != 20:
            raise ValueError(
                f"Unexpected sample counts for {region}/{metric}: "
                f"calibration={len(calibration_values)}, "
                f"test={len(test_values)}"
            )

        test_result = mannwhitneyu(
            test_values,
            calibration_values,
            alternative="two-sided",
            method="auto"
        )

        u_statistic = float(test_result.statistic)
        p_value = float(test_result.pvalue)

        # Positive effect means test values tend to be higher.
        rank_biserial = (
            2 * u_statistic /
            (len(test_values) * len(calibration_values))
        ) - 1

        results.append({
            "region": region,
            "metric": metric,
            "calibration_n": len(calibration_values),
            "test_n": len(test_values),
            "calibration_mean": sum(calibration_values) / len(calibration_values),
            "test_mean": sum(test_values) / len(test_values),
            "u_statistic": u_statistic,
            "p_value": p_value,
            "rank_biserial": rank_biserial,
        })

# Correct all 15 p-values together.
adjusted = multipletests(
    [result["p_value"] for result in results],
    alpha=0.05,
    method="fdr_bh"
)

for result, adjusted_p, rejected in zip(
    results,
    adjusted[1],
    adjusted[0]
):
    result["adjusted_p"] = float(adjusted_p)
    result["significant"] = bool(rejected)

print(
    f"\n{'REGION':<9}"
    f"{'METRIC':<10}"
    f"{'U':>10}"
    f"{'P VALUE':>14}"
    f"{'ADJ P':>14}"
    f"{'EFFECT':>12}"
    f"{'DIRECTION':>14}"
    f"{'FDR RESULT':>14}"
)

print("-" * 115)

for result in results:
    effect = result["rank_biserial"]

    if effect > 0:
        direction = "TEST HIGHER"
    elif effect < 0:
        direction = "TEST LOWER"
    else:
        direction = "EQUAL"

    significance = (
        "SIGNIFICANT"
        if result["significant"]
        else "NOT SIGNIFICANT"
    )

    print(
        f"{result['region']:<9}"
        f"{result['metric']:<10}"
        f"{result['u_statistic']:>10.1f}"
        f"{result['p_value']:>14.6g}"
        f"{result['adjusted_p']:>14.6g}"
        f"{effect:>12.4f}"
        f"{direction:>14}"
        f"{significance:>14}"
    )

output_file = "outputs/spatial_mann_whitney_results.csv"

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

print("\nTotal comparisons:", len(results))
print(
    "FDR-significant comparisons:",
    sum(result["significant"] for result in results)
)
print("Saved:", output_file)

print("\nNOTE:")
print("- Samples are independent calibration and normal test images.")
print("- Benjamini-Hochberg correction covers all 15 comparisons.")
print("- Positive rank-biserial effect means test distances tend higher.")
print("- Statistical significance does not establish the physical cause.")
