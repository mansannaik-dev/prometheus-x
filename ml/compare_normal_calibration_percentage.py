import csv
import statistics
from collections import defaultdict

path = "outputs/all_normal_test_spatial_comparison.csv"

with open(path, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for row in rows:
    groups[(row["region"], row["metric"])].append(row)

print("=" * 110)
print("PROMETHEUS-X | NORMAL TEST VS CALIBRATION PERCENTAGE DIFFERENCE")
print("=" * 110)

for region in ["centre", "ring", "outer"]:
    print(f"\nREGION: {region.upper()}")
    print("-" * 110)

    print(
        f"{'METRIC':<10}"
        f"{'TEST AVG':>15}"
        f"{'CALIB AVG':>15}"
        f"{'DIFFERENCE':>15}"
        f"{'CHANGE %':>13}"
        f"{'ABOVE CAL AVG':>16}"
    )

    for metric in ["mean", "median", "p90", "p95", "maximum"]:
        selected = groups[(region, metric)]

        test_values = [
            float(row["test_value"])
            for row in selected
        ]

        calibration_avg = float(
            selected[0]["calibration_mean"]
        )

        test_avg = statistics.mean(test_values)

        difference = test_avg - calibration_avg

        percentage = (
            difference / calibration_avg * 100
            if calibration_avg != 0
            else 0
        )

        above_average = sum(
            value > calibration_avg
            for value in test_values
        )

        print(
            f"{metric:<10}"
            f"{test_avg:>15.8f}"
            f"{calibration_avg:>15.8f}"
            f"{difference:>15.8f}"
            f"{percentage:>12.2f}%"
            f"{above_average:>12}/20"
        )

print("\nINTERPRETATION:")
print("- Positive percentage means test average is higher.")
print("- Negative percentage means test average is lower.")
print("- This is a descriptive comparison, not a statistical significance test.")
