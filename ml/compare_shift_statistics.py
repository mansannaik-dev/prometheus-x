
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

SPLIT_PATH = (
    PROJECT_ROOT / "configs" / "bottle_calibration_split.json"
)

MEMORY_BANK_PATH = (
    PROJECT_ROOT
    / "models"
    / "bottle_memory_bank_calibrated.pt"
)

CALIBRATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "distribution_shift_calibration.csv"
)

CALIBRATION_DIR = (
    PROJECT_ROOT / "data" / "bottle" / "train" / "good"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR / "shift_statistic_comparison.csv"
)

SAMPLE_COUNT = 10
NOISE_STANDARD_DEVIATION = 10.0
RANDOM_SEED = 42

SHIFT_P_THRESHOLD = 0.05
REVIEW_P_THRESHOLD = 0.10

STATISTICS = {
    "mean": "patch_mean_distance",
    "median": "patch_median_distance",
    "p90": "patch_p90_distance",
    "p95": "patch_p95_distance",
    "p99": "patch_p99_distance",
    "maximum": "patch_max_distance",
}


# --------------------------------------------------
# LOAD CALIBRATION REFERENCE
# --------------------------------------------------

def load_reference_scores():

    if not CALIBRATION_CSV.is_file():
        raise FileNotFoundError(CALIBRATION_CSV)

    reference_scores = defaultdict(list)

    with open(
        CALIBRATION_CSV,
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise ValueError("Calibration CSV has no header.")

        for column in STATISTICS.values():

            if column not in reader.fieldnames:
                raise ValueError(
                    f"Missing calibration statistic: {column}"
                )

        for row_number, row in enumerate(reader, start=2):

            for statistic, column in STATISTICS.items():

                try:
                    value = float(row[column])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid {column} at CSV row {row_number}."
                    ) from error

                if not np.isfinite(value):
                    raise ValueError(
                        f"Non-finite {column} at CSV row {row_number}."
                    )

                reference_scores[statistic].append(value)

    for statistic in STATISTICS:

        if len(reference_scores[statistic]) != 42:
            raise ValueError(
                f"Expected 42 reference scores for {statistic}, "
                f"found {len(reference_scores[statistic])}."
            )

    return reference_scores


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

        split = json.load(file)

    calibration_names = split["calibration_images"]
    memory_names = set(split["memory_bank_images"])

    if set(calibration_names) & memory_names:
        raise ValueError(
            "Calibration and memory bank image overlap detected."
        )

    if len(calibration_names) < SAMPLE_COUNT:
        raise ValueError(
            f"At least {SAMPLE_COUNT} calibration images required."
        )

    selected_names = calibration_names[:SAMPLE_COUNT]

    paths = []

    for name in selected_names:

        image_path = CALIBRATION_DIR / name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        paths.append(image_path)

    return paths


# --------------------------------------------------
# CREATE SYNTHETIC CONDITIONS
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

    image_array = np.asarray(
        original_image,
        dtype=np.float32,
    )

    rng = np.random.default_rng(
        RANDOM_SEED + image_index
    )

    noise = rng.normal(
        0.0,
        NOISE_STANDARD_DEVIATION,
        image_array.shape,
    )

    noisy_image = np.clip(
        image_array + noise,
        0,
        255,
    ).astype(np.uint8)

    variations["gaussian_noise_std10"] = (
        Image.fromarray(noisy_image)
    )

    return variations


# --------------------------------------------------
# EXTRACT PATCH DISTANCES
# --------------------------------------------------

@torch.no_grad()
def extract_patch_distances(
    image,
    processor,
    scorer,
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

    if patches.shape[1] != scorer.feature_dimension:
        raise ValueError(
            "Feature dimension does not match memory bank."
        )

    patch_distances = scorer.score_patches(patches)

    distances = (
        patch_distances
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    if not np.all(np.isfinite(distances)):
        raise ValueError(
            "Non-finite patch distances detected."
        )

    # Correct only harmless floating-point noise.
    tolerance = 1e-5

    if np.any(distances < -tolerance):
        raise ValueError(
            "Unexpected negative cosine distances."
        )

    distances = np.maximum(distances, 0.0)

    return distances, (height, width)


# --------------------------------------------------
# CALCULATE SIX STATISTICS
# --------------------------------------------------

def calculate_statistics(distances):

    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "p90": float(np.percentile(distances, 90)),
        "p95": float(np.percentile(distances, 95)),
        "p99": float(np.percentile(distances, 99)),
        "maximum": float(np.max(distances)),
    }


# --------------------------------------------------
# EMPIRICAL P-VALUE AND DECISION
# --------------------------------------------------

def evaluate_statistic(
    score,
    calibration_scores,
):

    calibration_count = len(calibration_scores)

    exceedances = sum(
        reference_score >= score
        for reference_score in calibration_scores
    )

    p_value = (
        1 + exceedances
    ) / (
        calibration_count + 1
    )

    if p_value <= SHIFT_P_THRESHOLD:
        decision = "DISTRIBUTION SHIFT SUSPECTED"

    elif p_value <= REVIEW_P_THRESHOLD:
        decision = "MANUAL REVIEW"

    else:
        decision = "NO SIGNIFICANT SHIFT EVIDENCE"

    return p_value, exceedances, decision


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("=" * 75)
    print("PROMETHEUS-X | FEATURE DISTANCE STATISTIC COMPARISON")
    print("=" * 75)

    if not MEMORY_BANK_PATH.is_file():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    print("\nLoading calibration reference distributions...")

    reference_scores = load_reference_scores()

    print("All six reference statistics loaded.")
    print("Reference images per statistic: 42")

    image_paths = load_calibration_images()

    print(
        f"\nSource images selected: {len(image_paths)}"
    )

    print("Conditions per image: 7")
    print(
        f"Total feature evaluations: "
        f"{len(image_paths) * 7}"
    )

    # --------------------------------------------------
    # LOAD MODEL COMPONENTS
    # --------------------------------------------------

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    # --------------------------------------------------
    # RUN ALL CONDITIONS
    # --------------------------------------------------

    records = []

    summary_data = defaultdict(
        lambda: defaultdict(list)
    )

    print("\nRunning statistic comparisons...\n")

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
            f"Source {image_index}/{len(image_paths)}: "
            f"{image_path.name}"
        )

        for condition, test_image in variations.items():

            distances, feature_shape = extract_patch_distances(
                test_image,
                processor,
                scorer,
                transform,
            )

            image_statistics = calculate_statistics(
                distances
            )

            for statistic, score in image_statistics.items():

                p_value, exceedances, decision = (
                    evaluate_statistic(
                        score,
                        reference_scores[statistic],
                    )
                )

                record = {
                    "source_image": image_path.name,
                    "condition": condition,
                    "statistic": statistic,
                    "score": score,
                    "normal_reference_p_value": p_value,
                    "calibration_exceedances": exceedances,
                    "decision": decision,
                    "patch_count": int(distances.size),
                    "feature_height": feature_shape[0],
                    "feature_width": feature_shape[1],
                }

                records.append(record)

                summary_data[statistic][condition].append(
                    record
                )

    # --------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------------------
    # PRINT CONDITION-WISE RESULTS
    # --------------------------------------------------

    conditions = [
        "original",
        "brightness_0.70",
        "brightness_1.30",
        "contrast_0.70",
        "contrast_1.30",
        "gaussian_blur_1.0",
        "gaussian_noise_std10",
    ]

    for statistic in STATISTICS:

        print("\n" + "=" * 100)
        print(
            f"STATISTIC: {statistic.upper()}"
        )
        print("=" * 100)

        print(
            f"{'Condition':<25}"
            f"{'Mean score':>15}"
            f"{'Median score':>15}"
            f"{'Shift':>10}"
            f"{'Review':>10}"
            f"{'No evidence':>15}"
        )

        print("-" * 100)

        for condition in conditions:

            condition_records = (
                summary_data[statistic][condition]
            )

            values = np.asarray(
                [
                    row["score"]
                    for row in condition_records
                ],
                dtype=np.float64,
            )

            shift_count = sum(
                row["decision"] == "DISTRIBUTION SHIFT SUSPECTED"
                for row in condition_records
            )

            review_count = sum(
                row["decision"] == "MANUAL REVIEW"
                for row in condition_records
            )

            no_shift_count = sum(
                row["decision"] == "NO SIGNIFICANT SHIFT EVIDENCE"
                for row in condition_records
            )

            print(
                f"{condition:<25}"
                f"{np.mean(values):>15.6f}"
                f"{np.median(values):>15.6f}"
                f"{shift_count:>10}"
                f"{review_count:>10}"
                f"{no_shift_count:>15}"
            )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("STATISTIC COMPARISON COMPLETED")
    print("=" * 75)

    print(f"Source images: {len(image_paths)}")
    print(f"Conditions: {len(conditions)}")
    print(f"Statistics: {len(STATISTICS)}")
    print(f"Total records: {len(records)}")

    print(f"\nCSV saved: {OUTPUT_CSV}")

    print("\nImportant limitations:")
    print(
        "The original ten images are part of the calibration "
        "reference set used in this exploratory comparison."
    )

    print(
        "Synthetic transformations are not independent "
        "real-camera validation."
    )

    print(
        "Do not select a final statistic or tune thresholds "
        "using these exploratory results."
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
