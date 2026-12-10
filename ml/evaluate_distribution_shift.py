
import csv
from collections import Counter, defaultdict
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer
from ml.distribution_shift import DistributionShiftDetector


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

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

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "test"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR
    / "distribution_shift_evaluation.csv"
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
    print("PROMETHEUS-X | FULL DISTRIBUTION SHIFT EVALUATION")
    print("=" * 70)

    # --------------------------------------------------
    # CHECK REQUIRED FILES
    # --------------------------------------------------

    required_paths = [
        MEMORY_BANK_PATH,
        SHIFT_CONFIG_PATH,
        CALIBRATION_CSV,
        TEST_DIR,
    ]

    for path in required_paths:

        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}"
            )

    # --------------------------------------------------
    # FIND TEST IMAGES
    # --------------------------------------------------

    image_paths = sorted(
        path
        for path in TEST_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError(
            "No test images found."
        )

    print(f"\nTest images found: {len(image_paths)}")

    # --------------------------------------------------
    # LOAD DISTRIBUTION SHIFT DETECTOR
    # --------------------------------------------------

    print("\nLoading normal-reference shift detector...")

    shift_detector = (
        DistributionShiftDetector.from_files(
            SHIFT_CONFIG_PATH,
            CALIBRATION_CSV,
            shift_p_threshold=0.05,
            review_p_threshold=0.10,
        )
    )

    print(
        f"Normal calibration images: "
        f"{shift_detector.calibration_count}"
    )

    print(
        f"Shift p-value threshold: "
        f"{shift_detector.shift_p_threshold}"
    )

    print(
        f"Manual-review p-value threshold: "
        f"{shift_detector.review_p_threshold}"
    )

    # --------------------------------------------------
    # LOAD FEATURE PROCESSOR
    # --------------------------------------------------

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    transform = load_transform()

    # --------------------------------------------------
    # LOAD CALIBRATED MEMORY BANK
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
    # PROCESS TEST IMAGES
    # --------------------------------------------------

    records = []

    decision_counts = Counter()

    category_results = defaultdict(Counter)

    print("\nEvaluating distribution shift...\n")

    for index, image_path in enumerate(
        image_paths,
        start=1,
    ):

        category = image_path.parent.name

        patches, feature_shape = extract_patch_features(
            image_path,
            processor,
            transform,
        )

        if patches.shape[1] != scorer.feature_dimension:
            raise ValueError(
                f"Feature dimension mismatch for "
                f"{image_path.name}."
            )

        # Calculate nearest-normal-neighbour cosine distance
        # for every patch.
        patch_distances = scorer.score_patches(patches)

        # Use the same P95 statistic used during calibration.
        shift_score = shift_detector.calculate_shift_score(
            patch_distances.detach().cpu().numpy()
        )

        result = shift_detector.evaluate(
            shift_score
        )

        # Dataset label is metadata only.
        # A defect category is NOT treated as a verified
        # distribution-shift ground-truth label.
        actual_label = (
            0 if category == "good" else 1
        )

        record = {
            "image": image_path.name,
            "category": category,
            "actual_product_label": actual_label,
            "shift_score": shift_score,
            "normal_reference_p_value": (
                result["normal_reference_p_value"]
            ),
            "calibration_exceedances": (
                result[
                    "calibration_scores_greater_or_equal"
                ]
            ),
            "calibration_count": (
                result["calibration_count"]
            ),
            "feature_height": feature_shape[0],
            "feature_width": feature_shape[1],
            "patch_count": int(patches.shape[0]),
            "shift_decision": result["decision"],
        }

        records.append(record)

        decision_counts[result["decision"]] += 1
        category_results[category][result["decision"]] += 1

        if index % 5 == 0 or index == len(image_paths):

            print(
                f"Processed {index}/{len(image_paths)}: "
                f"{image_path.name} | "
                f"Shift score: {shift_score:.6f} | "
                f"p-value: "
                f"{result['normal_reference_p_value']:.6f} | "
                f"{result['decision']}"
            )

    # --------------------------------------------------
    # SAVE PER-IMAGE CSV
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
    # OVERALL DECISION SUMMARY
    # --------------------------------------------------

    total = len(records)

    print("\n" + "=" * 70)
    print("OVERALL DISTRIBUTION SHIFT RESULTS")
    print("=" * 70)

    print(f"Total images: {total}")

    for decision in [
        "DISTRIBUTION SHIFT SUSPECTED",
        "MANUAL REVIEW",
        "NO SIGNIFICANT SHIFT EVIDENCE",
    ]:

        count = decision_counts[decision]

        percentage = (
            count / total * 100.0
        )

        print(
            f"{decision}: {count} "
            f"({percentage:.2f}%)"
        )

    # --------------------------------------------------
    # CATEGORY-WISE SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("CATEGORY-WISE DISTRIBUTION SHIFT RESULTS")
    print("=" * 70)

    print(
        f"{'Category':<20}"
        f"{'Total':>8}"
        f"{'Shift':>10}"
        f"{'Review':>10}"
        f"{'No evidence':>15}"
    )

    print("-" * 63)

    for category in sorted(category_results):

        counts = category_results[category]

        category_total = sum(counts.values())

        shift_count = counts[
            "DISTRIBUTION SHIFT SUSPECTED"
        ]

        review_count = counts[
            "MANUAL REVIEW"
        ]

        no_shift_count = counts[
            "NO SIGNIFICANT SHIFT EVIDENCE"
        ]

        print(
            f"{category:<20}"
            f"{category_total:>8}"
            f"{shift_count:>10}"
            f"{review_count:>10}"
            f"{no_shift_count:>15}"
        )

    # --------------------------------------------------
    # SHIFT SCORE SUMMARY
    # --------------------------------------------------

    all_shift_scores = np.asarray(
        [row["shift_score"] for row in records],
        dtype=np.float64,
    )

    print("\n" + "=" * 70)
    print("TEST IMAGE SHIFT SCORE STATISTICS")
    print("=" * 70)

    print(
        f"Minimum: {np.min(all_shift_scores):.8f}"
    )

    print(
        f"Maximum: {np.max(all_shift_scores):.8f}"
    )

    print(
        f"Mean: {np.mean(all_shift_scores):.8f}"
    )

    print(
        f"Median: {np.median(all_shift_scores):.8f}"
    )

    # --------------------------------------------------
    # OUTPUT SUMMARY
    # --------------------------------------------------

    print("\nPer-image results saved:")
    print(OUTPUT_CSV)

    print("\nFull distribution shift evaluation completed.")

    print("=" * 70)

    print(
        "\nIMPORTANT: These results measure unusualness "
        "relative to normal feature-distance references."
    )

    print(
        "Product defect labels are not ground-truth "
        "distribution-shift labels."
    )

    print(
        "Do not interpret the decision counts as "
        "distribution-shift detection accuracy."
    )


if __name__ == "__main__":
    main()
