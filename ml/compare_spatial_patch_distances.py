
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

TRAIN_GOOD_DIR = (
    PROJECT_ROOT / "data" / "bottle" / "train" / "good"
)

TEST_GOOD_DIR = (
    PROJECT_ROOT / "data" / "bottle" / "test" / "good"
)

SPLIT_PATH = (
    PROJECT_ROOT
    / "configs"
    / "bottle_calibration_split.json"
)

MEMORY_BANK_PATH = (
    PROJECT_ROOT
    / "models"
    / "bottle_memory_bank_calibrated.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR
    / "spatial_region_comparison.csv"
)

FLAGGED_IMAGES = [
    "007.png",
    "015.png",
    "019.png",
]

CALIBRATION_IMAGES = [
    "002.png",
    "064.png",
    "160.png",
]


# --------------------------------------------------
# FIXED SPATIAL REGION DEFINITIONS
# Radius is normalized by half the feature-grid size.
# --------------------------------------------------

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
# Same preprocessing as evaluation
# --------------------------------------------------

@torch.no_grad()
def extract_patch_features(
    image_path,
    processor,
    transform,
):

    with Image.open(image_path) as opened_image:
        image = opened_image.convert("RGB")

    input_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    feature_map = processor(input_tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    return patches, (height, width)


# --------------------------------------------------
# CREATE FIXED SPATIAL MASKS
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

    normalized_radius = (
        distance_from_centre / radius_scale
    )

    masks = {}

    for region_name, (lower, upper) in REGION_LIMITS.items():

        masks[region_name] = (
            (normalized_radius > lower)
            & (normalized_radius <= upper)
        )

    return masks


# --------------------------------------------------
# CALCULATE REGION STATISTICS
# --------------------------------------------------

def calculate_region_statistics(
    distance_map,
    masks,
):

    statistics = {}

    for region_name, mask in masks.items():

        values = distance_map[mask]

        if values.size == 0:
            raise ValueError(
                f"No patches found in region: {region_name}"
            )

        statistics[region_name] = {
            "patch_count": int(values.size),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "maximum": float(np.max(values)),
        }

    return statistics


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
            f"Feature dimension mismatch for {filename}."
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
            f"Patch count mismatch for {filename}."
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
            f"mean={values['mean']:.8f}  "
            f"median={values['median']:.8f}  "
            f"P90={values['p90']:.8f}  "
            f"P95={values['p95']:.8f}  "
            f"max={values['maximum']:.8f}"
        )

    return records


# --------------------------------------------------
# PRINT GROUP COMPARISON
# --------------------------------------------------

def print_group_comparison(records):

    print("\n" + "=" * 100)
    print("IMAGE-GROUP SPATIAL COMPARISON")
    print("=" * 100)

    groups = [
        "flagged_normal",
        "normal_calibration",
    ]

    metrics = [
        "mean_distance",
        "median_distance",
        "p90_distance",
        "p95_distance",
    ]

    for region_name in REGION_LIMITS:

        print(f"\nREGION: {region_name.upper()}")

        for metric in metrics:

            print(f"\n{metric}:")

            for group in groups:

                values = [
                    record[metric]
                    for record in records
                    if record["group"] == group
                    and record["region"] == region_name
                ]

                if not values:
                    raise RuntimeError(
                        f"Missing values for {group}, "
                        f"{region_name}, {metric}."
                    )

                group_mean = float(np.mean(values))

                print(
                    f"  {group:<20} "
                    f"{group_mean:.8f}"
                )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 75)
    print("PROMETHEUS-X | SPATIAL PATCH DISTANCE COMPARISON")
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
    # VERIFY CALIBRATION MEMBERSHIP
    # --------------------------------------------------

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    calibration_set = set(
        split_data["calibration_images"]
    )

    for filename in CALIBRATION_IMAGES:

        if filename not in calibration_set:
            raise ValueError(
                f"{filename} is not in the calibration split."
            )

    print("\nCalibration images verified against split file.")

    # --------------------------------------------------
    # CHECK SELECTED IMAGE FILES
    # --------------------------------------------------

    image_jobs = []

    for filename in FLAGGED_IMAGES:

        image_path = TEST_GOOD_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(
                f"Flagged test image not found: {image_path}"
            )

        image_jobs.append((
            filename,
            "flagged_normal",
            image_path,
        ))

    for filename in CALIBRATION_IMAGES:

        image_path = TRAIN_GOOD_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(
                f"Calibration image not found: {image_path}"
            )

        image_jobs.append((
            filename,
            "normal_calibration",
            image_path,
        ))

    # --------------------------------------------------
    # INITIALIZE MODEL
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
    # PROCESS ALL SIX IMAGES
    # --------------------------------------------------

    all_records = []

    for filename, group, image_path in image_jobs:

        records = process_image(
            filename,
            group,
            image_path,
            processor,
            transform,
            scorer,
        )

        all_records.extend(records)

    # --------------------------------------------------
    # SAVE CSV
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

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(all_records)

    # --------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------

    print_group_comparison(all_records)

    print("\n" + "=" * 75)
    print("SPATIAL COMPARISON COMPLETED")
    print("=" * 75)

    print(f"Images processed: {len(image_jobs)}")
    print(f"Region records: {len(all_records)}")
    print(f"CSV saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
