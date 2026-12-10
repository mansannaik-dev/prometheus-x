import csv
import statistics
from collections import defaultdict

path = "outputs/all_normal_test_spatial_comparison.csv"

with open(path, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for row in rows:
    groups[(row["region"], row["metric"])].append(row)

print("=" * 105)
print("PROMETHEUS-X | ALL NORMAL TEST SPATIAL DISTRIBUTION SUMMARY")
print("=" * 105)

for region in ["centre", "ring", "outer"]:
    print(f"\nREGION: {region.upper()}")
    print("-" * 105)
    print(
        f"{'METRIC':<10}"
        f"{'TEST MEAN':>14}"
        f"{'TEST MEDIAN':>14}"
        f"{'CALIB MEAN':>14}"
        f"{'AVG RANK':>13}"
        f"{'RANK >=95%':>14}"
        f"{'ABOVE MAX':>13}"
    )

    for metric in ["mean", "median", "p90", "p95", "maximum"]:
        selected = groups[(region, metric)]

        values = [float(r["test_value"]) for r in selected]
        calibration_mean = float(selected[0]["calibration_mean"])
        ranks = [float(r["percentile_rank"]) for r in selected]

        high_rank = sum(rank >= 95 for rank in ranks)
        above_max = sum(
            r["above_calibration_max"].strip().lower() == "true"
            for r in selected
        )

        print(
            f"{metric:<10}"
            f"{statistics.mean(values):>14.8f}"
            f"{statistics.median(values):>14.8f}"
            f"{calibration_mean:>14.8f}"
            f"{statistics.mean(ranks):>12.2f}%"
            f"{high_rank:>10}/20"
            f"{above_max:>10}/20"
        )

print("\nNOTE: Percentile ranks are empirical comparisons against 42 calibration images.")
