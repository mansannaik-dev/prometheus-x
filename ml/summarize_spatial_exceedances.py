import csv
from collections import defaultdict

path = "outputs/all_normal_test_spatial_comparison.csv"

with open(path, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(list)

for row in rows:
    groups[(row["region"], row["metric"])].append(row)

for region in ["centre", "ring", "outer"]:
    for metric in ["mean", "median", "p90", "p95", "maximum"]:
        selected = groups[(region, metric)]
        above = [
            row["image"]
            for row in selected
            if row["above_calibration_max"].strip().lower() == "true"
        ]

        print(
            f"{region:8} {metric:8} "
            f"above_max={len(above):2}/20  images={above}"
        )
