
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# ==================================================
# CONFIGURATION
# ==================================================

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

OUTPUT_RAW_CSV = (
    OUTPUT_DIR / "shift_statistics_full_calibration.csv"
)

OUTPUT_SUMMARY_CSV = (
    OUTPUT_DIR / "shift_statistics_full_calibration_summary.csv"
)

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

DECISION_LEVELS = {
    "NO SIGNIFICANT SHIFT EVIDENCE": 0,
    "MANUAL REVIEW": 1,
    "DISTRIBUTION SHIFT SUSPECTED": 2,
}


# ==================================================
# LOAD AND VALIDATE CALIBRATION DATA
# ==================================================

def load_calibration_data():

    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(SPLIT_PATH)

    if not CALIBRATION_CSV.is_file():
        raise FileNotFoundError(CALIBRATION_CSV)

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split = json.load(file)

    calibration_names = split["calibration_images"]
    memory_names = set(split["memory_bank_images"])

    if len(calibration_names) != 42:
        raise ValueError(
            f"Expected 42 calibration images, "
            f"found {len(calibration_names)}."
        )

    if len(calibration_names) != len(set(calibration_names)):
        raise ValueError("Duplicate calibration images detected.")

    if set(calibration_names) & memory_names:
        raise ValueError(
            "Calibration images overlap with memory bank images."
        )

    reference_by_image = {}
    metadata_by_image = {}

    with open(
        CALIBRATION_CSV,
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "image",
            "patch_count",
            "feature_height",
            "feature_width",
            *STATISTICS.values(),
        }

        if (
            reader.fieldnames is None
            or not required_columns.issubset(set(reader.fieldnames))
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

            try:
                metadata = {
                    "patch_count": int(row["patch_count"]),
                    "feature_height": int(row["feature_height"]),
                    "feature_width": int(row["feature_width"]),
                }
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid feature metadata at row {row_number}."
                ) from error

            reference_by_image[image_name] = values
            metadata_by_image[image_name] = metadata

    if set(reference_by_image) != set(calibration_names):
        raise ValueError(
            "Calibration CSV does not match the calibration split."
        )

    image_paths = []

    for image_name in calibration_names:

        image_path = CALIBRATION_DIR / image_name

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        image_paths.append(image_path)

    return (
        split,
        reference_by_image,
        metadata_by_image,
        image_paths,
    )


# ==================================================
# CREATE SYNTHETIC TRANSFORMATIONS
# ==================================================

def create_variations(original_image, image_index):

    variations = {
        "original": original_image.copy(),

        "brightness_0.70": ImageEnhance.Brightness(
            original_image
        ).enhance(0.70),

        "brightness_1.30": ImageEnhance.Brightness(
            original_image
        ).enhance(1.30),

        "contrast_0.70": ImageEnhance.Contrast(
            original_image
        ).enhance(0.70),

        "contrast_1.30": ImageEnhance.Contrast(
            original_image
        ).enhance(1.30),

        "gaussian_blur_1.0": original_image.filter(
            ImageFilter.GaussianBlur(radius=1.0)
        ),
    }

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

    variations["gaussian_noise_std10"] = Image.fromarray(
        noisy_array
    )

    return variations


# ==================================================
# EXTRACT PATCH DISTANCES
# ==================================================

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

    tolerance = 1e-5

    if np.any(distances < -tolerance):
        raise ValueError(
            "Unexpected negative cosine distances."
        )

    # Correct harmless floating-point rounding noise.
    distances = np.maximum(distances, 0.0)

    return distances, (height, width)


# ==================================================
# CALCULATE SIX STATISTICS
# ==================================================

def calculate_statistics(distances):

    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "p90": float(np.percentile(distances, 90)),
        "p95": float(np.percentile(distances, 95)),
        "p99": float(np.percentile(distances, 99)),
        "maximum": float(np.max(distances)),
    }


# ==================================================
# LEAVE-ONE-OUT EMPIRICAL P-VALUE
# ==================================================

def evaluate_leave_one_out(score, reference_scores):

    if len(reference_scores) != 41:
        raise ValueError(
            "Expected exactly 41 reference scores."
        )

    exceedances = sum(
        reference_score >= score
        for reference_score in reference_scores
    )

    p_value = (
        1 + exceedances
    ) / 42

    if p_value <= SHIFT_P_THRESHOLD:
        decision = "DISTRIBUTION SHIFT SUSPECTED"

    elif p_value <= REVIEW_P_THRESHOLD:
        decision = "MANUAL REVIEW"

    else:
        decision = "NO SIGNIFICANT SHIFT EVIDENCE"

    return p_value, exceedances, decision


# ==================================================
# SAVE CSV
# ==================================================

def save_csv(path, records):

    if not records:
        raise ValueError(
            f"No records available for {path.name}."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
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


# ==================================================
# BUILD PAIRED SUMMARY
# ==================================================

def build_paired_summary(raw_records):

    indexed = {}

    for row in raw_records:

        key = (
            row["source_image"],
            row["statistic"],
            row["condition"],
        )

        if key in indexed:
            raise ValueError(
                f"Duplicate result record: {key}"
            )

        indexed[key] = row

    source_images = sorted({
        row["source_image"]
        for row in raw_records
    })

    summary_records = []

    for statistic in STATISTICS:

        for condition in CONDITIONS:

            if condition == "original":
                continue

            score_deltas = []
            percentage_changes = []
            p_value_deltas = []

            escalations = 0
            de_escalations = 0
            unchanged = 0

            more_unusual = 0
            less_unusual = 0

            new_shift_warnings = 0
            total_shift_warnings = 0
            manual_reviews = 0
            no_evidence = 0

            for image_name in source_images:

                original = indexed[
                    (image_name, statistic, "original")
                ]

                transformed = indexed[
                    (image_name, statistic, condition)
                ]

                original_score = float(original["score"])
                transformed_score = float(transformed["score"])

                original_p = float(
                    original["normal_reference_p_value"]
                )

                transformed_p = float(
                    transformed["normal_reference_p_value"]
                )

                score_delta = (
                    transformed_score - original_score
                )

                score_deltas.append(score_delta)

                if abs(original_score) > 1e-12:
                    percentage_changes.append(
                        score_delta / abs(original_score) * 100.0
                    )

                p_value_delta = transformed_p - original_p
                p_value_deltas.append(p_value_delta)

                if p_value_delta < -1e-12:
                    more_unusual += 1

                elif p_value_delta > 1e-12:
                    less_unusual += 1

                original_level = DECISION_LEVELS[
                    original["decision"]
                ]

                transformed_level = DECISION_LEVELS[
                    transformed["decision"]
                ]

                if transformed_level > original_level:
                    escalations += 1

                elif transformed_level < original_level:
                    de_escalations += 1

                else:
                    unchanged += 1

                if (
                    transformed["decision"]
                    == "DISTRIBUTION SHIFT SUSPECTED"
                ):

                    total_shift_warnings += 1

                    if (
                        original["decision"]
                        != "DISTRIBUTION SHIFT SUSPECTED"
                    ):
                        new_shift_warnings += 1

                elif transformed["decision"] == "MANUAL REVIEW":
                    manual_reviews += 1

                else:
                    no_evidence += 1

            summary_records.append({
                "statistic": statistic,
                "condition": condition,
                "source_image_count": len(source_images),
                "mean_original_score": mean([
                    float(indexed[(image_name, statistic, "original")]["score"])
                    for image_name in source_images
                ]),

                "mean_transformed_score": mean([
                    float(indexed[(image_name, statistic, condition)]["score"])
                    for image_name in source_images
                ]),

                "mean_score_change": mean(score_deltas),
                "median_score_change": median(score_deltas),
                "mean_percentage_change": (
                    mean(percentage_changes)
                    if percentage_changes else 0.0
                ),
                "mean_p_value_change": mean(p_value_deltas),
                "more_unusual_count": more_unusual,
                "less_unusual_count": less_unusual,
                "decision_escalations": escalations,
                "decision_de_escalations": de_escalations,
                "unchanged_decisions": unchanged,
                "new_shift_warnings": new_shift_warnings,
                "total_shift_warnings": total_shift_warnings,
                "manual_review_count": manual_reviews,
                "no_evidence_count": no_evidence,
            })

    return summary_records


# ==================================================
# PRINT SUMMARY
# ==================================================

def print_summary(summary_records):

    for statistic in STATISTICS:

        print("\n" + "=" * 110)
        print(
            f"FULL CALIBRATION PAIRED ANALYSIS: {statistic.upper()}"
        )
        print("=" * 110)

        print(
            f"{'Condition':<25}"
            f"{'Mean Δ':>12}"
            f"{'Median Δ':>12}"
            f"{'Mean % Δ':>12}"
            f"{'P-value Δ':>12}"
            f"{'Escalated':>12}"
            f"{'New flags':>11}"
        )

        print("-" * 96)

        for row in summary_records:

            if row["statistic"] != statistic:
                continue

            print(
                f"{row['condition']:<25}"
                f"{row['mean_score_change']:>12.6f}"
                f"{row['median_score_change']:>12.6f}"
                f"{row['mean_percentage_change']:>11.2f}%"
                f"{row['mean_p_value_change']:>12.6f}"
                f"{row['decision_escalations']:>12}"
                f"{row['new_shift_warnings']:>11}"
            )


# ==================================================
# MAIN
# ==================================================

def main():

    print("=" * 80)
    print("PROMETHEUS-X | FULL CALIBRATION SHIFT STATISTIC EXPERIMENT")
    print("=" * 80)

    if not MEMORY_BANK_PATH.is_file():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    (
        split,
        reference_by_image,
        metadata_by_image,
        image_paths,
    ) = load_calibration_data()

    image_count = len(image_paths)

    expected_raw_records = (
        image_count
        * len(CONDITIONS)
        * len(STATISTICS)
    )

    expected_paired_comparisons = (
        image_count
        * (len(CONDITIONS) - 1)
        * len(STATISTICS)
    )

    print("\nDATASET VALIDATION")
    print("-" * 55)

    print(
        f"Memory bank images: "
        f"{split['memory_bank_count']}"
    )

    print(f"Calibration images: {image_count}")
    print(f"Statistics: {len(STATISTICS)}")
    print(f"Conditions per image: {len(CONDITIONS)}")
    print(f"Expected raw records: {expected_raw_records}")
    print(
        f"Paired transformation comparisons: "
        f"{expected_paired_comparisons}"
    )

    print("Reference samples per comparison: 41")
    print("Self-reference exclusion: Enabled")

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
    # PROCESS ALL 42 IMAGES
    # --------------------------------------------------

    raw_records = []

    print("\nRunning full calibration experiment...\n")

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

        # Exclude the current source image from its own reference.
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
                    f"Expected 41 reference scores for "
                    f"{image_name}, {statistic}."
                )

        for condition in CONDITIONS:

            if condition == "original":

                image_statistics = reference_by_image[image_name]
                metadata = metadata_by_image[image_name]

                feature_height = metadata["feature_height"]
                feature_width = metadata["feature_width"]
                patch_count = metadata["patch_count"]

            else:

                distances, feature_shape = extract_patch_distances(
                    variations[condition],
                    processor,
                    scorer,
                    transform,
                )

                image_statistics = calculate_statistics(distances)

                feature_height = feature_shape[0]
                feature_width = feature_shape[1]
                patch_count = int(distances.size)

            for statistic, score in image_statistics.items():

                p_value, exceedances, decision = (
                    evaluate_leave_one_out(
                        score,
                        loo_reference[statistic],
                    )
                )

                raw_records.append({
                    "source_image": image_name,
                    "condition": condition,
                    "statistic": statistic,
                    "score": score,
                    "normal_reference_p_value": p_value,
                    "calibration_exceedances": exceedances,
                    "reference_count": 41,
                    "decision": decision,
                    "patch_count": patch_count,
                    "feature_height": feature_height,
                    "feature_width": feature_width,
                })

        if image_index % 5 == 0 or image_index == image_count:
            print(
                f"Processed {image_index}/{image_count} "
                f"calibration images"
            )

    if len(raw_records) != expected_raw_records:
        raise RuntimeError(
            f"Expected {expected_raw_records} records, "
            f"generated {len(raw_records)}."
        )

    # --------------------------------------------------
    # BUILD PAIRED SUMMARY
    # --------------------------------------------------

    summary_records = build_paired_summary(raw_records)

    expected_summary_records = (
        len(STATISTICS)
        * (len(CONDITIONS) - 1)
    )

    if len(summary_records) != expected_summary_records:
        raise RuntimeError(
            "Unexpected paired summary record count."
        )

    # --------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------

    save_csv(OUTPUT_RAW_CSV, raw_records)
    save_csv(OUTPUT_SUMMARY_CSV, summary_records)

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print_summary(summary_records)

    print("\n" + "=" * 80)
    print("FULL CALIBRATION EXPERIMENT COMPLETED")
    print("=" * 80)

    print(f"Normal calibration images: {image_count}")
    print(f"Statistics: {len(STATISTICS)}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Total raw records: {len(raw_records)}")
    print(
        f"Paired transformation comparisons: "
        f"{expected_paired_comparisons}"
    )

    print(f"\nRaw results: {OUTPUT_RAW_CSV}")
    print(f"Paired summary: {OUTPUT_SUMMARY_CSV}")

    print("\nImportant limitations:")
    print(
        "Each original image is excluded from its own "
        "leave-one-out reference distribution."
    )
    print(
        "Synthetic variations are exploratory and are not "
        "independent real-camera validation."
    )
    print(
        "No model parameters or calibration thresholds were changed."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
