
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer
from ml.distribution_shift import DistributionShiftDetector


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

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

SHIFT_CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "bottle_distribution_shift.json"
)

CALIBRATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "distribution_shift_calibration.csv"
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
    / "synthetic_distribution_shift_results.csv"
)

SAMPLE_COUNT = 10
NOISE_STANDARD_DEVIATION = 10.0
RANDOM_SEED = 42

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
}


# --------------------------------------------------
# LOAD CALIBRATION IMAGES
# --------------------------------------------------

def load_calibration_images():

    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(SPLIT_PATH)

    with open(
        SPLIT_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        split = __import__("json").load(file)

    calibration_names = split["calibration_images"]

    if len(calibration_names) < SAMPLE_COUNT:
        raise ValueError(
            f"At least {SAMPLE_COUNT} calibration images are required."
        )

    memory_names = set(split["memory_bank_images"])

    if memory_names.intersection(calibration_names):
        raise ValueError(
            "Calibration images overlap with memory bank images."
        )

    selected_names = calibration_names[:SAMPLE_COUNT]

    image_paths = []

    for name in selected_names:

        image_path = CALIBRATION_DIR / name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image format: {image_path}"
            )

        image_paths.append(image_path)

    return image_paths


# --------------------------------------------------
# CREATE SYNTHETIC IMAGE VARIATIONS
# --------------------------------------------------

def create_variations(original_image, image_index):

    variations = {}

    variations["original"] = original_image.copy()

    variations["brightness_0.70"] = (
        ImageEnhance.Brightness(
            original_image
        ).enhance(0.70)
    )

    variations["brightness_1.30"] = (
        ImageEnhance.Brightness(
            original_image
        ).enhance(1.30)
    )

    variations["contrast_0.70"] = (
        ImageEnhance.Contrast(
            original_image
        ).enhance(0.70)
    )

    variations["contrast_1.30"] = (
        ImageEnhance.Contrast(
            original_image
        ).enhance(1.30)
    )

    variations["gaussian_blur_1.0"] = (
        original_image.filter(
            ImageFilter.GaussianBlur(radius=1.0)
        )
    )

    # Reproducible additive Gaussian sensor-like noise.
    image_array = np.asarray(
        original_image,
        dtype=np.float32,
    )

    rng = np.random.default_rng(
        RANDOM_SEED + image_index
    )

    noise = rng.normal(
        loc=0.0,
        scale=NOISE_STANDARD_DEVIATION,
        size=image_array.shape,
    )

    noisy_array = np.clip(
        image_array + noise,
        0,
        255,
    ).astype(np.uint8)

    variations["gaussian_noise_std10"] = (
        Image.fromarray(noisy_array, mode="RGB")
    )

    return variations


# --------------------------------------------------
# EXTRACT PATCH FEATURES
# --------------------------------------------------

@torch.no_grad()
def extract_patch_features(
    image,
    processor,
    transform,
):

    input_tensor = transform(
        image
    ).unsqueeze(0).to(DEVICE)

    feature_map = processor(input_tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    return patches, (height, width)


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("=" * 70)
    print("PROMETHEUS-X | SYNTHETIC DISTRIBUTION SHIFT EXPERIMENT")
    print("=" * 70)

    required_paths = [
        MEMORY_BANK_PATH,
        SHIFT_CONFIG_PATH,
        CALIBRATION_CSV,
    ]

    for path in required_paths:

        if not path.is_file():
            raise FileNotFoundError(path)

    image_paths = load_calibration_images()

    print(f"\nNormal calibration images selected: {len(image_paths)}")
    print("Synthetic conditions per image: 7")
    print(f"Total image evaluations: {len(image_paths) * 7}")

    # --------------------------------------------------
    # LOAD DETECTOR
    # --------------------------------------------------

    print("\nLoading normal-reference detector...")

    detector = DistributionShiftDetector.from_files(
        SHIFT_CONFIG_PATH,
        CALIBRATION_CSV,
        shift_p_threshold=0.05,
        review_p_threshold=0.10,
    )

    # --------------------------------------------------
    # LOAD FEATURE PROCESSOR
    # --------------------------------------------------

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    # --------------------------------------------------
    # LOAD MEMORY BANK
    # --------------------------------------------------

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    # --------------------------------------------------
    # RUN EXPERIMENT
    # --------------------------------------------------

    records = []

    condition_results = defaultdict(list)

    print("\nRunning synthetic shift experiments...\n")

    for image_index, image_path in enumerate(
        image_paths,
        start=1,
    ):

        with Image.open(image_path) as opened_image:
            original_image = opened_image.convert("RGB")

        variations = create_variations(
            original_image,
            image_index,
        )

        print(
            f"Processing source image "
            f"{image_index}/{len(image_paths)}: "
            f"{image_path.name}"
        )

        for condition, test_image in variations.items():

            patches, feature_shape = extract_patch_features(
                test_image,
                processor,
                transform,
            )

            if patches.shape[1] != scorer.feature_dimension:
                raise ValueError(
                    f"Feature dimension mismatch: {image_path.name}"
                )

            patch_distances = scorer.score_patches(
                patches
            )

            shift_score = detector.calculate_shift_score(
                patch_distances.detach().cpu().numpy()
            )

            result = detector.evaluate(
                shift_score
            )

            record = {
                "source_image": image_path.name,
                "condition": condition,
                "shift_score": shift_score,
                "normal_reference_p_value": (
                    result["normal_reference_p_value"]
                ),
                "calibration_exceedances": (
                    result["calibration_scores_greater_or_equal"]
                ),
                "decision": result["decision"],
                "patch_count": int(patches.shape[0]),
                "feature_height": feature_shape[0],
                "feature_width": feature_shape[1],
            }

            records.append(record)

            condition_results[condition].append(
                shift_score
            )

            print(
                f"  {condition:<24}"
                f"score={shift_score:.6f}  "
                f"p={result['normal_reference_p_value']:.6f}  "
                f"{result['decision']}"
            )

    # --------------------------------------------------
    # SAVE PER-IMAGE RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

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
    # CONDITION-WISE SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 90)
    print("SYNTHETIC DISTRIBUTION SHIFT SUMMARY")
    print("=" * 90)

    print(
        f"{'Condition':<25}"
        f"{'Mean score':>15}"
        f"{'Median score':>15}"
        f"{'Minimum':>13}"
        f"{'Maximum':>13}"
        f"{'Shift flags':>13}"
    )

    print("-" * 94)

    for condition, scores in condition_results.items():

        score_array = np.asarray(
            scores,
            dtype=np.float64,
        )

        shift_flags = sum(
            record["decision"] == "DISTRIBUTION SHIFT SUSPECTED"
            for record in records
            if record["condition"] == condition
        )

        print(
            f"{condition:<25}"
            f"{np.mean(score_array):>15.6f}"
            f"{np.median(score_array):>15.6f}"
            f"{np.min(score_array):>13.6f}"
            f"{np.max(score_array):>13.6f}"
            f"{shift_flags:>13}"
        )

    # --------------------------------------------------
    # DECISION DISTRIBUTION
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("DECISION COUNTS BY CONDITION")
    print("=" * 70)

    for condition in condition_results:

        condition_records = [
            record
            for record in records
            if record["condition"] == condition
        ]

        shift_count = sum(
            record["decision"] == "DISTRIBUTION SHIFT SUSPECTED"
            for record in condition_records
        )

        review_count = sum(
            record["decision"] == "MANUAL REVIEW"
            for record in condition_records
        )

        normal_count = sum(
            record["decision"] == "NO SIGNIFICANT SHIFT EVIDENCE"
            for record in condition_records
        )

        print(
            f"{condition:<25}"
            f"Shift: {shift_count:>3} | "
            f"Review: {review_count:>3} | "
            f"No evidence: {normal_count:>3}"
        )

    # --------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("SYNTHETIC SHIFT EXPERIMENT COMPLETED")
    print("=" * 70)

    print(f"Evaluations: {len(records)}")
    print(f"Source images: {len(image_paths)}")
    print(f"CSV saved: {OUTPUT_CSV}")

    print("\nImportant:")
    print(
        "These are synthetic paired stress tests, not "
        "independent real-camera validation."
    )

    print(
        "The original images belong to the same calibration "
        "set used to establish the reference distribution."
    )

    print(
        "Do not interpret shift flags as proof of camera drift."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
