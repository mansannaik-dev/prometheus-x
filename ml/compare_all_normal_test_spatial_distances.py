
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

TRAIN_GOOD_DIR = PROJECT_ROOT / "data" / "bottle" / "train" / "good"
TEST_GOOD_DIR = PROJECT_ROOT / "data" / "bottle" / "test" / "good"

SPLIT_PATH = PROJECT_ROOT / "configs" / "bottle_calibration_split.json"
MEMORY_BANK_PATH = PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = OUTPUT_DIR / "all_normal_test_spatial_comparison.csv"

REGION_LIMITS = {
    "centre": (0.00, 0.30),
    "ring": (0.30, 0.78),
    "outer": (0.78, 2.00),
}

METRICS = {
    "mean": "mean_distance",
    "median": "median_distance",
    "p90": "p90_distance",
    "p95": "p95_distance",
    "maximum": "maximum_distance",
}


def load_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


@torch.no_grad()
def extract_patch_features(image_path, processor, transform):

    with Image.open(image_path) as image:
        image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(DEVICE)
    feature_map = processor(tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    return patches, height, width


def create_region_masks(height, width):

    centre_y = (height - 1) / 2.0
    centre_x = (width - 1) / 2.0
    radius_scale = min(height, width) / 2.0

    y, x = np.ogrid[0:height, 0:width]

    radius = np.sqrt(
        (y - centre_y) ** 2 + (x - centre_x) ** 2
    ) / radius_scale

    return {
        name: (radius > lower) & (radius <= upper)
        for name, (lower, upper) in REGION_LIMITS.items()
    }


def calculate_statistics(distance_map, masks):

    results = {}

    for region, mask in masks.items():

        values = distance_map[mask]

        results[region] = {
            "patch_count": int(values.size),
            "mean_distance": float(np.mean(values)),
            "median_distance": float(np.median(values)),
            "p90_distance": float(np.percentile(values, 90)),
            "p95_distance": float(np.percentile(values, 95)),
            "maximum_distance": float(np.max(values)),
        }

    return results


@torch.no_grad()
def process_image(filename, group, path, processor, transform, scorer):

    print(f"Processing {group}: {filename}")

    patches, height, width = extract_patch_features(
        path, processor, transform
    )

    if patches.shape[1] != scorer.feature_dimension:
        raise ValueError(f"Feature dimension mismatch: {filename}")

    distances = (
        scorer.score_patches(patches)
        .detach()
        .cpu()
        .numpy()
    )

    if len(distances) != height * width:
        raise ValueError(f"Patch count mismatch: {filename}")

    distance_map = distances.reshape(height, width)
    masks = create_region_masks(height, width)
    statistics = calculate_statistics(distance_map, masks)

    records = []

    for region, values in statistics.items():

        record = {
            "group": group,
            "image": filename,
            "region": region,
            "feature_height": height,
            "feature_width": width,
            **values,
        }

        records.append(record)

        print(
            f"  {region:<8} "
            f"mean={values['mean_distance']:.8f} "
            f"P90={values['p90_distance']:.8f}"
        )

    return records


def compare_against_calibration(calibration_records, test_records):

    comparison = []

    for test in test_records:

        for metric, column in METRICS.items():

            reference = np.array([
                row[column]
                for row in calibration_records
                if row["region"] == test["region"]
            ], dtype=float)

            if len(reference) != 42:
                raise RuntimeError(
                    f"Expected 42 calibration values for "
                    f"{test['region']}, got {len(reference)}"
                )

            value = float(test[column])

            comparison.append({
                "image": test["image"],
                "region": test["region"],
                "metric": metric,
                "test_value": value,
                "calibration_count": len(reference),
                "calibration_mean": float(np.mean(reference)),
                "calibration_min": float(np.min(reference)),
                "calibration_max": float(np.max(reference)),
                "percentile_rank": float(
                    np.count_nonzero(reference <= value)
                    / len(reference) * 100
                ),
                "empirical_upper_tail": float(
                    (1 + np.count_nonzero(reference >= value))
                    / (len(reference) + 1)
                ),
                "above_calibration_max": bool(
                    value > np.max(reference)
                ),
            })

    return comparison


def save_csv(path, records):

    if not records:
        raise RuntimeError("No records to save.")

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)


def print_ring_summary(records):

    print("\n" + "=" * 90)
    print("ALL 20 NORMAL TEST IMAGES | RING REGION")
    print("=" * 90)

    for metric in ("mean", "median", "p90", "p95"):

        selected = [
            row for row in records
            if row["region"] == "ring" and row["metric"] == metric
        ]

        print(f"\n{metric.upper()}")

        for row in selected:

            print(
                f"{row['image']:<12} "
                f"value={row['test_value']:.8f} "
                f"rank={row['percentile_rank']:6.2f}% "
                f"upper_tail={row['empirical_upper_tail']:.5f} "
                f"above_max={row['above_calibration_max']}"
            )


@torch.no_grad()
def main():

    print("=" * 75)
    print("PROMETHEUS-X | ALL NORMAL TEST SPATIAL COMPARISON")
    print("=" * 75)

    for path in (
        TRAIN_GOOD_DIR,
        TEST_GOOD_DIR,
        SPLIT_PATH,
        MEMORY_BANK_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing path: {path}")

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split = json.load(file)

    calibration_images = split["calibration_images"]

    if len(calibration_images) != 42:
        raise ValueError(
            f"Expected 42 calibration images, got {len(calibration_images)}"
        )

    test_images = sorted(
        path.name
        for path in TEST_GOOD_DIR.glob("*.png")
    )

    if len(test_images) != 20:
        raise ValueError(
            f"Expected 20 normal test PNG images, got {len(test_images)}"
        )

    missing_calibration = [
        name for name in calibration_images
        if not (TRAIN_GOOD_DIR / name).is_file()
    ]

    if missing_calibration:
        raise FileNotFoundError(
            f"Missing calibration files: {missing_calibration}"
        )

    print("\nCalibration images:", len(calibration_images))
    print("Normal test images:", len(test_images))

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    transform = load_transform()

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    calibration_records = []

    print("\nProcessing calibration images...")

    for filename in calibration_images:

        calibration_records.extend(
            process_image(
                filename,
                "normal_calibration",
                TRAIN_GOOD_DIR / filename,
                processor,
                transform,
                scorer,
            )
        )

    if len(calibration_records) != 42 * 3:
        raise RuntimeError("Calibration record count is incorrect.")

    test_records = []

    print("\nProcessing all normal test images...")

    for filename in test_images:

        test_records.extend(
            process_image(
                filename,
                "normal_test",
                TEST_GOOD_DIR / filename,
                processor,
                transform,
                scorer,
            )
        )

    if len(test_records) != 20 * 3:
        raise RuntimeError("Test record count is incorrect.")

    comparison = compare_against_calibration(
        calibration_records,
        test_records,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_csv(OUTPUT_CSV, comparison)

    print_ring_summary(comparison)

    print("\n" + "=" * 75)
    print("COMPARISON COMPLETED")
    print("=" * 75)

    print("Calibration images:", len(calibration_images))
    print("Normal test images:", len(test_images))
    print("Calibration region records:", len(calibration_records))
    print("Test region records:", len(test_records))
    print("Comparison records:", len(comparison))
    print("Output:", OUTPUT_CSV)

    print(
        "\nNote: These are exploratory spatial comparisons. "
        "They do not establish camera drift or defect causation."
    )


if __name__ == "__main__":
    main()
