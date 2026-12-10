import csv
import statistics
from collections import defaultdict

CALIBRATION_FILE = "outputs/all_calibration_spatial_region_statistics.csv"
TEST_FILE = "outputs/all_normal_test_spatial_comparison.csv"

metrics = {
    "mean": "mean_distance",
    "median": "median_distance",
    "p90": "p90_distance",
    "p95": "p95_distance",
    "maximum": "maximum_distance",
}

regions = ["centre", "ring", "outer"]


def percentile(values, percent):
    values = sorted(values)

    if not values:
        raise ValueError("Cannot calculate percentile of empty data.")

    position = (len(values) - 1) * percent
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


def describe(values):
    return {
        "q1": percentile(values, 0.25),
        "median": statistics.median(values),
        "q3": percentile(values, 0.75),
        "iqr": percentile(values, 0.75) - percentile(values, 0.25),
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.mean(values),
    }


calibration_groups = defaultdict(list)
test_groups = defaultdict(list)

with open(CALIBRATION_FILE, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        key = (row["region"], row["group"])
        calibration_groups[key].append(row)

with open(TEST_FILE, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        key = (row["region"], row["metric"])
        test_groups[key].append(row)

print("=" * 125)
print("PROMETHEUS-X | CALIBRATION VS NORMAL TEST DISTRIBUTION OVERLAP")
print("=" * 125)

for region in regions:
    print(f"\nREGION: {region.upper()}")
    print("-" * 125)

    print(
        f"{'METRIC':<10}"
        f"{'CAL Q1':>13}"
        f"{'CAL MED':>13}"
        f"{'CAL Q3':>13}"
        f"{'TEST Q1':>13}"
        f"{'TEST MED':>13}"
        f"{'TEST Q3':>13}"
        f"{'TEST > CAL Q3':>16}"
        f"{'IQR OVERLAP':>15}"
    )

    for metric, column in metrics.items():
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

        cal = describe(calibration_values)
        test = describe(test_values)

        above_q3 = sum(
            value > cal["q3"]
            for value in test_values
        )

        overlap_low = max(cal["q1"], test["q1"])
        overlap_high = min(cal["q3"], test["q3"])

        if overlap_high >= overlap_low:
            overlap = "YES"
        else:
            overlap = "NO"

        print(
            f"{metric:<10}"
            f"{cal['q1']:>13.6f}"
            f"{cal['median']:>13.6f}"
            f"{cal['q3']:>13.6f}"
            f"{test['q1']:>13.6f}"
            f"{test['median']:>13.6f}"
            f"{test['q3']:>13.6f}"
            f"{above_q3:>12}/20"
            f"{overlap:>15}"
        )

print("\nINTERPRETATION GUIDE")
print("- Q1, median and Q3 describe the middle 50% of each distribution.")
print("- IQR overlap YES means the two interquartile ranges intersect.")
print("- Test > CAL Q3 counts test images above the calibration upper quartile.")
print("- This is descriptive distribution analysis, not a significance test.")
