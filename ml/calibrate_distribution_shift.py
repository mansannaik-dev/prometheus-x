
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

# Primary distribution-shift statistic
SHIFT_PERCENTILE = 90.0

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

CALIBRATION_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "train"
    / "good"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR
    / "distribution_shift_calibration.csv"
)

OUTPUT_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "bottle_distribution_shift.json"
)

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}


# --------------------------------------------------
# LOAD AND VALIDATE CALIBRATION SPLIT
# --------------------------------------------------

def load_calibration_images():

    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(SPLIT_PATH)

    with open(
        SPLIT_PATH,
        "r",
        encoding="utf-8",
    ) as config_file:

        split = json.load(config_file)

    calibration_images = split["calibration_images"]
    memory_images = split["memory_bank_images"]

    if not calibration_images:
        raise ValueError(
            "Calibration image list is empty."
        )

    if len(calibration_images) != split["calibration_count"]:
        raise ValueError(
            "Calibration image count does not match split metadata."
        )

    if len(memory_images) != split["memory_bank_count"]:
        raise ValueError(
            "Memory bank image count does not match split metadata."
        )

    overlap = (
        set(calibration_images)
        & set(memory_images)
    )

    if overlap:
        raise ValueError(
            f"Calibration and memory bank overlap detected: {overlap}"
        )

    if len(calibration_images) != len(set(calibration_images)):
        raise ValueError(
            "Duplicate calibration image names detected."
        )

    image_paths = []

    for image_name in calibration_images:

        image_path = CALIBRATION_DIR / image_name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported calibration image: {image_path}"
            )

        image_paths.append(image_path)

    return split, image_paths


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def load_transform():

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


# --------------------------------------------------
# EXTRACT PATCH FEATURES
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
# CALCULATE IMAGE-LEVEL SHIFT STATISTICS
# --------------------------------------------------

def calculate_shift_statistics(
    patch_scores,
    feature_shape,
):

    scores = (
        patch_scores
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    if scores.size == 0:
        raise ValueError(
            "No patch distances were generated."
        )

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "Non-finite patch distances detected."
        )

    statistics = {
        "patch_count": int(scores.size),

        "patch_mean_distance": float(
            np.mean(scores)
        ),

        "patch_median_distance": float(
            np.median(scores)
        ),

        "patch_p90_distance": float(
            np.percentile(scores, 90)
        ),

        "patch_p95_distance": float(
            np.percentile(scores, 95)
        ),

        "patch_p99_distance": float(
            np.percentile(scores, 99)
        ),

        "patch_max_distance": float(
            np.max(scores)
        ),

        "feature_height": int(feature_shape[0]),
        "feature_width": int(feature_shape[1]),
    }

    return statistics


# --------------------------------------------------
# MAIN CALIBRATION
# --------------------------------------------------

def main():

    print("=" * 70)
    print("PROMETHEUS-X | DISTRIBUTION SHIFT CALIBRATION")
    print("=" * 70)

    print(
        f"\nPrimary shift statistic: "
        f"P{SHIFT_PERCENTILE:g}"
    )

    if not MEMORY_BANK_PATH.is_file():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # VERIFY DATA SPLIT
    # --------------------------------------------------

    split, calibration_paths = load_calibration_images()

    print("\nDATASET SPLIT")
    print("-" * 45)

    print(
        f"Normal memory bank images: "
        f"{split['memory_bank_count']}"
    )

    print(
        f"Normal calibration images: "
        f"{len(calibration_paths)}"
    )

    print(
        f"Calibration and memory bank overlap: "
        f"{len(set(split['calibration_images']) & set(split['memory_bank_images']))}"
    )

    # --------------------------------------------------
    # LOAD FEATURE PROCESSOR
    # --------------------------------------------------

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    transform = load_transform()

    # --------------------------------------------------
    # LOAD REFERENCE MEMORY BANK
    # --------------------------------------------------

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    print(
        f"Feature dimension: "
        f"{scorer.feature_dimension}"
    )

    # --------------------------------------------------
    # PROCESS NORMAL CALIBRATION IMAGES
    # --------------------------------------------------

    records = []

    print(
        "\nCalculating P90 reference feature distances...\n"
    )

    selected_statistic = (
        f"patch_p{int(SHIFT_PERCENTILE)}_distance"
    )

    for index, image_path in enumerate(
        calibration_paths,
        start=1,
    ):

        patches, feature_shape = extract_patch_features(
            image_path,
            processor,
            transform,
        )

        if patches.shape[1] != scorer.feature_dimension:
            raise ValueError(
                f"Feature dimension mismatch for {image_path.name}."
            )

        patch_scores = scorer.score_patches(patches)

        statistics = calculate_shift_statistics(
            patch_scores,
            feature_shape,
        )

        record = {
            "image": image_path.name,
            **statistics,
            "shift_score": statistics[selected_statistic],
        }

        records.append(record)

        print(
            f"Processed {index}/{len(calibration_paths)}: "
            f"{image_path.name} | "
            f"P90 Shift score: {record['shift_score']:.8f}"
        )

    if len(records) != split["calibration_count"]:
        raise RuntimeError(
            "Not all calibration images were processed."
        )

    # --------------------------------------------------
    # SAVE IMAGE-LEVEL CALIBRATION SCORES
    # --------------------------------------------------

    fieldnames = list(records[0].keys())

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------------------
    # BUILD P90 REFERENCE DISTRIBUTION
    # --------------------------------------------------

    shift_scores = np.asarray(
        [
            record["shift_score"]
            for record in records
        ],
        dtype=np.float64,
    )

    reference_statistics = {
        "minimum": float(np.min(shift_scores)),

        "maximum": float(np.max(shift_scores)),

        "mean": float(np.mean(shift_scores)),

        "standard_deviation": float(
            np.std(shift_scores, ddof=1)
        ),

        "median": float(
            np.percentile(shift_scores, 50)
        ),

        "p90": float(
            np.percentile(shift_scores, 90)
        ),

        "p95": float(
            np.percentile(shift_scores, 95)
        ),

        "p99": float(
            np.percentile(shift_scores, 99)
        ),
    }

    # --------------------------------------------------
    # SAVE CONFIGURATION
    # --------------------------------------------------

    configuration = {
        "dataset": "MVTec AD Bottle",

        "method": (
            f"{int(SHIFT_PERCENTILE)}th percentile of per-patch "
            "nearest-neighbour cosine distances"
        ),

        "shift_score_type": (
            f"Image-level {int(SHIFT_PERCENTILE)}th percentile "
            "of patch cosine distances"
        ),

        "shift_percentile": SHIFT_PERCENTILE,

        "calibration_image_count": len(records),

        "memory_bank_image_count": (
            split["memory_bank_count"]
        ),

        "memory_bank_path": (
            "models/bottle_memory_bank_calibrated.pt"
        ),

        "feature_dimension": scorer.feature_dimension,

        "feature_map_resolution": [
            records[0]["feature_height"],
            records[0]["feature_width"],
        ],

        "input_image_size": IMAGE_SIZE,

        "random_seed": split["random_seed"],

        "calibration_images_excluded_from_memory_bank": True,

        "reference_statistics": reference_statistics,

        "reference_csv": (
            "outputs/distribution_shift_calibration.csv"
        ),

        "decision_thresholds": None,
    }

    with open(
        OUTPUT_CONFIG,
        "w",
        encoding="utf-8",
    ) as config_file:

        json.dump(
            configuration,
            config_file,
            indent=4,
        )

    # --------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("P90 DISTRIBUTION SHIFT REFERENCE SUMMARY")
    print("=" * 70)

    print(f"Calibration images: {len(records)}")

    print(
        f"Patch count per image: "
        f"{records[0]['patch_count']}"
    )

    print(
        f"Selected shift statistic: "
        f"P{SHIFT_PERCENTILE:g}"
    )

    print("\nSHIFT SCORE STATISTICS")
    print("-" * 45)

    for name, value in reference_statistics.items():
        print(f"{name}: {value:.8f}")

    print("\nOUTPUT FILES")
    print("-" * 45)

    print(f"Calibration CSV: {OUTPUT_CSV}")
    print(f"Configuration: {OUTPUT_CONFIG}")

    print("\nDistribution shift calibration completed.")

    print(
        "\nImportant: These reference scores measure "
        "feature-distance unusualness. They do not "
        "identify the cause of a distribution change."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
