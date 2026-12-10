import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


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

PNG_OUTPUT = OUTPUT_DIR / "spatial_distribution_comparison.png"
PDF_OUTPUT = OUTPUT_DIR / "spatial_distribution_comparison.pdf"

REGIONS = ["centre", "ring", "outer"]

METRICS = [
    "mean",
    "median",
    "p90",
    "p95",
    "maximum"
]

METRIC_LABELS = {
    "mean": "Mean",
    "median": "Median",
    "p90": "P90",
    "p95": "P95",
    "maximum": "Maximum"
}

SEED = 42


# --------------------------------------------------
# LOAD CALIBRATION DATA
# --------------------------------------------------

calibration = defaultdict(list)

with CALIBRATION_FILE.open(
    "r", newline="", encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        region = row["region"]

        for metric in METRICS:
            value = float(row[f"{metric}_distance"])
            calibration[(region, metric)].append(value)


# --------------------------------------------------
# LOAD NORMAL TEST DATA
# --------------------------------------------------

test = defaultdict(list)

with TEST_FILE.open(
    "r", newline="", encoding="utf-8"
) as file:

    reader = csv.DictReader(file)

    for row in reader:
        region = row["region"]
        metric = row["metric"]

        if metric in METRICS:
            test[(region, metric)].append(
                float(row["test_value"])
            )


# --------------------------------------------------
# VALIDATE INPUT DATA
# --------------------------------------------------

print("=" * 85)
print("PROMETHEUS-X | SPATIAL DISTRIBUTION VISUALIZATION")
print("=" * 85)

for region in REGIONS:
    for metric in METRICS:

        key = (region, metric)

        if len(calibration[key]) != 42:
            raise ValueError(
                f"{key}: expected 42 calibration values, "
                f"found {len(calibration[key])}"
            )

        if len(test[key]) != 20:
            raise ValueError(
                f"{key}: expected 20 test values, "
                f"found {len(test[key])}"
            )

print("Calibration images: 42")
print("Normal test images: 20")
print("Regions: 3")
print("Metrics per region: 5")
print("All input data validated successfully.")


# --------------------------------------------------
# CREATE FIGURE
# --------------------------------------------------

rng = np.random.default_rng(SEED)

fig, axes = plt.subplots(
    nrows=3,
    ncols=5,
    figsize=(19, 12),
    constrained_layout=True
)

fig.suptitle(
    "PROMETHEUS-X: Spatial Patch-Distance Distribution Comparison",
    fontsize=17,
    fontweight="bold"
)

group_labels = [
    "Calibration (n=42)",
    "Normal test (n=20)"
]


# --------------------------------------------------
# DRAW 15 COMPARISON PANELS
# --------------------------------------------------

for row_index, region in enumerate(REGIONS):

    for col_index, metric in enumerate(METRICS):

        ax = axes[row_index, col_index]

        key = (region, metric)

        calibration_values = np.asarray(
            calibration[key],
            dtype=float
        )

        test_values = np.asarray(
            test[key],
            dtype=float
        )

        groups = [
            calibration_values,
            test_values
        ]

        # Boxplots show median and interquartile range.
        box = ax.boxplot(
            groups,
            positions=[1, 2],
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={
                "color": "black",
                "linewidth": 1.5
            },
            whiskerprops={
                "linewidth": 1.1
            },
            capprops={
                "linewidth": 1.1
            }
        )

        # Differentiate the two groups.
        box["boxes"][0].set_facecolor("#8CB9D9")
        box["boxes"][1].set_facecolor("#E8A66B")

        box["boxes"][0].set_alpha(0.75)
        box["boxes"][1].set_alpha(0.75)

        # Overlay individual image measurements.
        calibration_jitter = rng.normal(
            0, 0.045, len(calibration_values)
        )

        test_jitter = rng.normal(
            0, 0.045, len(test_values)
        )

        ax.scatter(
            1 + calibration_jitter,
            calibration_values,
            s=13,
            alpha=0.48,
            zorder=3
        )

        ax.scatter(
            2 + test_jitter,
            test_values,
            s=17,
            alpha=0.65,
            zorder=3
        )

        # Panel title.
        ax.set_title(
            METRIC_LABELS[metric],
            fontsize=11,
            fontweight="bold"
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(
            ["Calibration", "Normal test"],
            rotation=20,
            ha="right",
            fontsize=8
        )

        ax.set_ylabel(
            "Patch distance",
            fontsize=8
        )

        ax.tick_params(
            axis="y",
            labelsize=8
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.30
        )

        ax.set_xlim(0.55, 2.45)

        # Keep distance scale starting at zero.
        ax.set_ylim(bottom=0)

        # Label each row with its spatial region.
        if col_index == 0:
            ax.text(
                -0.48,
                0.5,
                region.upper(),
                transform=ax.transAxes,
                rotation=90,
                va="center",
                ha="center",
                fontsize=12,
                fontweight="bold"
            )


# --------------------------------------------------
# FIGURE FOOTNOTE
# --------------------------------------------------

fig.text(
    0.5,
    -0.015,
    (
        "Each point represents one image. "
        "Boxes show the interquartile range and median. "
        "Whiskers use the default 1.5 × IQR convention. "
        "Outlier points are displayed individually; "
        "boxplot fliers are hidden to avoid duplication."
    ),
    ha="center",
    fontsize=9
)


# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

fig.savefig(
    PNG_OUTPUT,
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    PDF_OUTPUT,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print()
print("=" * 85)
print("VISUALIZATION COMPLETED")
print("=" * 85)

print(f"PNG: {PNG_OUTPUT}")
print(f"PDF: {PDF_OUTPUT}")

print()
print("Generated 15 panels:")
for region in REGIONS:
    print(f"  {region}: 5 metrics")

print()
print("No detector, calibration or threshold files were modified.")
