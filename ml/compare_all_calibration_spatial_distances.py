
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

TRAIN_GOOD_DIR = PROJECT_ROOT / "data" / "bottle" / "train" / "good"
TEST_GOOD_DIR = PROJECT_ROOT / "data" / "bottle" / "test" / "good"

SPLIT_PATH = PROJECT_ROOT / "configs" / "bottle_calibration_split.json"

MEMORY_BANK_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

CALIBRATION_OUTPUT_CSV = (
    OUTPUT_DIR / "all_calibration_spatial_region_statistics.csv"
)

COMPARISON_OUTPUT_CSV = (
    OUTPUT_DIR / "flagged_vs_42_calibration_spatial_comparison.csv"
)

FLAGGED_IMAGES = [
    "007.png",
    "015.png",
    "019.png",
]

SPATIAL_METRICS = [
    "mean",
    "median",
    "p90",
    "p95",
    "maximum",
]

REGION_LIMITS = {
    "centre": (0.00, 0.30),
    "ring": (0.30, 0.78),
    "outer": (0.78, 2.00),
}


# --------------------------------------------------
# IMAGE TRANSFORM
# --------------------------------------------------

def load_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

@torch.no_grad()
def extract_patch_features(image_path, processor, transform):

    with Image.open(image_path) as opened_image:
        image = opened_image.convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    feature_map = processor(input_tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    return patches, (height, width)


# --------------------------------------------------
# SPATIAL MASKS
# --------------------------------------------------

def create_region_masks(height, width):

    centre_y = (height - 1) / 2.0
    centre_x = (width - 1) / 2.0

    radius_scale = min(height, width) / 2.0

    y_coordinates, x_coordinates = np.ogrid[
        0:height,
        0:width,
    ]

    distance_from_centre = np.sqrt(
        (y_coordinates - centre_y) ** 2
        + (x_coordinates - centre_x) ** 2
    )

    normalized_radius = distance_from_centre / radius_scale

    masks = {}

    for region_name, (lower, upper) in REGION_LIMITS.items():

        masks[region_name] = (
            (normalized_radius > lower)
            & (normalized_radius <= upper)
        )

    return masks


# --------------------------------------------------
# REGION STATISTICS
# --------------------------------------------------

def calculate_region_statistics(distance_map, masks):

    results = {}

    for region_name, mask in masks.items():

        values = distance_map[mask]

        if values.size == 0:
            raise ValueError(
                f"No patches found in region {region_name}."
            )

        results[region_name] = {
            "patch_count": int(values.size),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "maximum": float(np.max(values)),
        }

    return results


# --------------------------------------------------
# PROCESS ONE IMAGE
# --------------------------------------------------

@torch.no_grad()
def process_image(
    filename,
    group,
    image_path,
    processor,
    transform,
    scorer,
):

    print(f"\nProcessing {group}: {filename}")

    patches, feature_shape = extract_patch_features(
        image_path,
        processor,
        transform,
    )

    height, width = feature_shape

    if patches.shape[1] != scorer.feature_dimension:
        raise ValueError(
            f"Feature dimension mismatch: {filename}"
        )

    patch_distances = scorer.score_patches(patches)

    distances = (
        patch_distances
        .detach()
        .cpu()
        .numpy()
    )

    if len(distances) != height * width:
        raise ValueError(
            f"Patch count mismatch: {filename}"
        )

    distance_map = distances.reshape(height, width)

    masks = create_region_masks(height, width)

    statistics = calculate_region_statistics(
        distance_map,
        masks,
    )

    records = []

    for region_name, values in statistics.items():

        record = {
            "group": group,
            "image": filename,
            "region": region_name,
            "feature_height": height,
            "feature_width": width,
            "patch_count": values["patch_count"],
            "mean_distance": values["mean"],
            "median_distance": values["median"],
            "p90_distance": values["p90"],
            "p95_distance": values["p95"],
            "maximum_distance": values["maximum"],
        }

        records.append(record)

        print(
            f"  {region_name:<8} "
            f"mean={values['mean']:.8f} "
            f"P90={values['p90']:.8f} "
            f"P95={values['p95']:.8f}"
        )

    return records


# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

def save_csv(output_path, records, fieldnames):

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)


# --------------------------------------------------
# BUILD FLAGGED VS CALIBRATION COMPARISON
# --------------------------------------------------

def build_comparison(calibration_records, flagged_records):

    comparison_records = []

    metric_columns = {
        "mean": "mean_distance",
        "median": "median_distance",
        "p90": "p90_distance",
        "p95": "p95_distance",
        "maximum": "maximum_distance",
    }

    for flagged in flagged_records:

        region = flagged["region"]

        for metric_name, column_name in metric_columns.items():

            reference_values = np.array([
                record[column_name]
                for record in calibration_records
                if record["region"] == region
            ], dtype=float)

            if len(reference_values) != 42:
                raise RuntimeError(
                    f"Expected 42 reference values for "
                    f"{region}, received {len(reference_values)}."
                )

            flagged_value = float(flagged[column_name])

            reference_mean = float(np.mean(reference_values))
            reference_std = float(np.std(reference_values, ddof=1))
            reference_min = float(np.min(reference_values))
            reference_max = float(np.max(reference_values))

            percentile_rank = (
                np.count_nonzero(reference_values <= flagged_value)
                / len(reference_values)
            ) * 100.0

            upper_tail_p = (
                1 + np.count_nonzero(reference_values >= flagged_value)
            ) / (len(reference_values) + 1)

            difference = flagged_value - reference_mean

            if reference_mean != 0:
                percentage_difference = (
                    difference / reference_mean
                ) * 100.0
            else:
                percentage_difference = float("nan")

            comparison_records.append({
                "flagged_image": flagged["image"],
                "region": region,
                "metric": metric_name,
                "flagged_value": flagged_value,
                "calibration_count": len(reference_values),
                "calibration_mean": reference_mean,
                "calibration_std": reference_std,
                "calibration_min": reference_min,
                "calibration_max": reference_max,
                "difference_from_calibration_mean": difference,
                "percentage_difference_from_mean": percentage_difference,
                "percentile_rank": percentile_rank,
                "empirical_upper_tail_p": upper_tail_p,
                "above_calibration_max": flagged_value > reference_max,
            })

    return comparison_records


# --------------------------------------------------
# PRINT FINAL SUMMARY
# --------------------------------------------------

def print_comparison_summary(records):

    print("\n" + "=" * 100)
    print("FLAGGED IMAGE VS ALL 42 NORMAL CALIBRATION IMAGES")
    print("=" * 100)

    for region in REGION_LIMITS:

        print(f"\nREGION: {region.upper()}")

        for metric in SPATIAL_METRICS:

            print(f"\nMetric: {metric}")

            matching = [
                record
                for record in records
                if record["region"] == region
                and record["metric"] == metric
            ]

            for record in matching:

                print(
                    f"  {record['flagged_image']:<10} "
                    f"value={record['flagged_value']:.8f} "
                    f"reference_mean={record['calibration_mean']:.8f} "
                    f"reference_range="
                    f"[{record['calibration_min']:.8f}, "
                    f"{record['calibration_max']:.8f}] "
                    f"rank={record['percentile_rank']:.1f}% "
                    f"upper_tail_p="
                    f"{record['empirical_upper_tail_p']:.5f} "
                    f"above_max={record['above_calibration_max']}"
                )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 75)
    print("PROMETHEUS-X | ALL 42 CALIBRATION SPATIAL COMPARISON")
    print("=" * 75)

    required_paths = [
        TRAIN_GOOD_DIR,
        TEST_GOOD_DIR,
        SPLIT_PATH,
        MEMORY_BANK_PATH,
    ]

    for path in required_paths:

        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}"
            )

    # --------------------------------------------------
    # LOAD AND VALIDATE CALIBRATION SPLIT
    # --------------------------------------------------

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    calibration_images = split_data["calibration_images"]

    if len(calibration_images) != 42:
        raise ValueError(
            f"Expected 42 calibration images, "
            f"found {len(calibration_images)}."
        )

    if len(set(calibration_images)) != 42:
        raise ValueError(
            "Duplicate calibration image names found."
        )

    print("\nVerified calibration image count: 42")

    # --------------------------------------------------
    # VALIDATE CALIBRATION FILES BY THEIR ACTUAL PATHS
    # --------------------------------------------------

    missing_calibration = [
        filename
        for filename in calibration_images
        if not (TRAIN_GOOD_DIR / filename).is_file()
    ]

    if missing_calibration:
        raise FileNotFoundError(
            "Calibration images missing from train/good: "
            + ", ".join(missing_calibration)
        )

    # --------------------------------------------------
    # VALIDATE FLAGGED TEST FILES
    # --------------------------------------------------

    missing_flagged = [
        filename
        for filename in FLAGGED_IMAGES
        if not (TEST_GOOD_DIR / filename).is_file()
    ]

    if missing_flagged:
        raise FileNotFoundError(
            "Flagged images missing from test/good: "
            + ", ".join(missing_flagged)
        )

    print("Verified all 42 calibration files in train/good.")
    print("Verified all 3 flagged files in test/good.")

    print(
        "\nNote: Identical filenames across train/good and "
        "test/good are allowed because they are separate paths."
    )

    # --------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    transform = load_transform()

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    # --------------------------------------------------
    # PROCESS ALL 42 CALIBRATION IMAGES
    # --------------------------------------------------

    calibration_records = []

    print("\nProcessing all 42 calibration images...")

    for filename in calibration_images:

        image_path = TRAIN_GOOD_DIR / filename

        records = process_image(
            filename,
            "normal_calibration",
            image_path,
            processor,
            transform,
            scorer,
        )

        calibration_records.extend(records)

    if len(calibration_records) != 42 * len(REGION_LIMITS):
        raise RuntimeError(
            "Unexpected calibration record count: "
            f"{len(calibration_records)}"
        )

    # --------------------------------------------------
    # PROCESS THREE FLAGGED NORMAL TEST IMAGES
    # --------------------------------------------------

    flagged_records = []

    print("\nProcessing three flagged normal test images...")

    for filename in FLAGGED_IMAGES:

        image_path = TEST_GOOD_DIR / filename

        records = process_image(
            filename,
            "flagged_normal",
            image_path,
            processor,
            transform,
            scorer,
        )

        flagged_records.extend(records)

    if len(flagged_records) != 3 * len(REGION_LIMITS):
        raise RuntimeError(
            "Unexpected flagged record count: "
            f"{len(flagged_records)}"
        )

    # --------------------------------------------------
    # SAVE ALL CALIBRATION STATISTICS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "group",
        "image",
        "region",
        "feature_height",
        "feature_width",
        "patch_count",
        "mean_distance",
        "median_distance",
        "p90_distance",
        "p95_distance",
        "maximum_distance",
    ]

    save_csv(
        CALIBRATION_OUTPUT_CSV,
        calibration_records,
        fieldnames,
    )

    # --------------------------------------------------
    # BUILD AND SAVE COMPARISON
    # --------------------------------------------------

    comparison_records = build_comparison(
        calibration_records,
        flagged_records,
    )

    comparison_fields = [
        "flagged_image",
        "region",
        "metric",
        "flagged_value",
        "calibration_count",
        "calibration_mean",
        "calibration_std",
        "calibration_min",
        "calibration_max",
        "difference_from_calibration_mean",
        "percentage_difference_from_mean",
        "percentile_rank",
        "empirical_upper_tail_p",
        "above_calibration_max",
    ]

    save_csv(
        COMPARISON_OUTPUT_CSV,
        comparison_records,
        comparison_fields,
    )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print_comparison_summary(comparison_records)

    print("\n" + "=" * 75)
    print("ALL 42 CALIBRATION COMPARISON COMPLETED")
    print("=" * 75)

    print("Calibration images processed: 42")
    print("Flagged images processed: 3")
    print(f"Calibration records: {len(calibration_records)}")
    print(f"Comparison records: {len(comparison_records)}")

    print(f"\nCalibration CSV: {CALIBRATION_OUTPUT_CSV}")
    print(f"Comparison CSV: {COMPARISON_OUTPUT_CSV}")

    print(
        "\nNote: Empirical upper-tail values are descriptive "
        "comparisons, not formal significance tests. "
        "The three flagged images were selected after observing "
        "their original shift decisions."
    )


if __name__ == "__main__":
    main()
