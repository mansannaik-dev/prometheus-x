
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
# PROJECT CONFIGURATION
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
    OUTPUT_DIR / "shift_statistics_leave_one_out.csv"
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

CONDITIONS = [
    "original",
    "brightness_0.70",
    "brightness_1.30",
    "contrast_0.70",
    "contrast_1.30",
    "gaussian_blur_1.0",
    "gaussian_noise_std10",
]


# --------------------------------------------------
# LOAD SPLIT AND REFERENCE STATISTICS
# --------------------------------------------------

def load_reference_data():

    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(SPLIT_PATH)

    if not CALIBRATION_CSV.is_file():
        raise FileNotFoundError(CALIBRATION_CSV)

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
            "Calibration and memory bank images overlap."
        )

    if len(calibration_names) != split["calibration_count"]:
        raise ValueError(
            "Calibration count does not match split metadata."
        )

    if len(calibration_names) != len(set(calibration_names)):
        raise ValueError(
            "Duplicate calibration image names detected."
        )

    reference_by_image = {}

    with open(
        CALIBRATION_CSV,
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "image",
            *STATISTICS.values(),
        }

        if (
            reader.fieldnames is None
            or not required_columns.issubset(
                set(reader.fieldnames)
            )
        ):
            raise ValueError(
                "Calibration CSV is missing required columns."
            )

        for row_number, row in enumerate(reader, start=2):

            image_name = row["image"]

            if image_name in reference_by_image:
                raise ValueError(
                    f"Duplicate calibration record: {image_name}"
                )

            values = {}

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

                values[statistic] = value

            reference_by_image[image_name] = values

    if set(reference_by_image) != set(calibration_names):
        raise ValueError(
            "Calibration CSV image names do not exactly match "
            "the calibration split."
        )

    selected_names = calibration_names[:SAMPLE_COUNT]

    if len(selected_names) != SAMPLE_COUNT:
        raise ValueError(
            f"Expected {SAMPLE_COUNT} selected images."
        )

    image_paths = []

    for image_name in selected_names:

        image_path = CALIBRATION_DIR / image_name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        image_paths.append(image_path)

    return split, reference_by_image, image_paths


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
        Image.fromarray(noisy_array)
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

    # Handle harmless floating-point rounding.
    tolerance = 1e-5

    if np.any(distances < -tolerance):
        raise ValueError(
            "Unexpected negative cosine distances."
        )

    distances = np.maximum(distances, 0.0)

    return distances, (height, width)


# --------------------------------------------------
# CALCULATE FEATURE-DISTANCE STATISTICS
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
# LEAVE-ONE-OUT EMPIRICAL P-VALUE
# --------------------------------------------------

def evaluate_leave_one_out(
    score,
    reference_scores,
):

    if len(reference_scores) != 41:
        raise ValueError(
            "Leave-one-out reference must contain exactly 41 scores."
        )

    exceedances = sum(
        reference_score >= score
        for reference_score in reference_scores
    )

    # One new observation plus 41 reference observations.
    p_value = (
        1 + exceedances
    ) / (
        len(reference_scores) + 1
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

    print("=" * 80)
    print("PROMETHEUS-X | LEAVE-ONE-OUT SHIFT STATISTIC COMPARISON")
    print("=" * 80)

    if not MEMORY_BANK_PATH.is_file():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    split, reference_by_image, image_paths = (
        load_reference_data()
    )

    print("\nREFERENCE VALIDATION")
    print("-" * 55)

    print(
        f"Memory bank images: "
        f"{split['memory_bank_count']}"
    )

    print(
        f"Normal calibration images: "
        f"{len(reference_by_image)}"
    )

    print(
        f"Selected source images: "
        f"{len(image_paths)}"
    )

    print("Reference samples per evaluation: 41")
    print(f"Statistics: {len(STATISTICS)}")
    print(f"Conditions: {len(CONDITIONS)}")

    expected_records = (
        len(image_paths)
        * len(CONDITIONS)
        * len(STATISTICS)
    )

    print(f"Expected output records: {expected_records}")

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
    # RUN LEAVE-ONE-OUT EVALUATION
    # --------------------------------------------------

    records = []

    summary_data = defaultdict(
        lambda: defaultdict(list)
    )

    print("\nRunning leave-one-out comparisons...\n")

    for image_index, image_path in enumerate(
        image_paths,
        start=1,
    ):

        image_name = image_path.name

        with Image.open(image_path) as opened_image:
            original_image = opened_image.convert("RGB")

        variations = create_variations(
            original_image,
            image_index,
        )

        # Exclude this source image's original calibration
        # scores from every statistic's reference distribution.
        loo_reference = {}

        for statistic in STATISTICS:

            loo_reference[statistic] = [
                values[statistic]
                for reference_image, values
                in reference_by_image.items()
                if reference_image != image_name
            ]

            if len(loo_reference[statistic]) != 41:
                raise ValueError(
                    f"Invalid leave-one-out reference for "
                    f"{image_name}, statistic {statistic}."
                )

        print(
            f"Source {image_index}/{len(image_paths)}: "
            f"{image_name} | "
            f"Reference samples: 41"
        )

        for condition in CONDITIONS:

            test_image = variations[condition]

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
                    evaluate_leave_one_out(
                        score,
                        loo_reference[statistic],
                    )
                )

                record = {
                    "source_image": image_name,
                    "condition": condition,
                    "statistic": statistic,
                    "score": score,
                    "normal_reference_p_value": p_value,
                    "calibration_exceedances": exceedances,
                    "reference_count": 41,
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
    # VERIFY RECORD COUNT
    # --------------------------------------------------

    if len(records) != expected_records:
        raise RuntimeError(
            f"Expected {expected_records} records, "
            f"generated {len(records)}."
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
    # CONDITION-WISE RESULTS
    # --------------------------------------------------

    for statistic in STATISTICS:

        print("\n" + "=" * 100)
        print(
            f"LEAVE-ONE-OUT STATISTIC: {statistic.upper()}"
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

        for condition in CONDITIONS:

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

    print("\n" + "=" * 80)
    print("LEAVE-ONE-OUT COMPARISON COMPLETED")
    print("=" * 80)

    print(f"Source images: {len(image_paths)}")
    print(f"Conditions per image: {len(CONDITIONS)}")
    print(f"Statistics: {len(STATISTICS)}")
    print(f"Reference samples per evaluation: 41")
    print(f"Total records: {len(records)}")

    print(f"\nCSV saved: {OUTPUT_CSV}")

    print("\nImportant limitations:")
    print(
        "Each original image is excluded from its own "
        "normal reference distribution."
    )

    print(
        "Synthetic transformations are still exploratory "
        "and are not independent real-camera validation."
    )

    print(
        "Do not select final thresholds using these test results."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
