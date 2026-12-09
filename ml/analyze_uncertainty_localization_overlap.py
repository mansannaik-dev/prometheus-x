
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

MEMORY_BANK_PATH = (
    PROJECT_ROOT
    / "models"
    / "bottle_memory_bank_calibrated.pt"
)

PIXEL_THRESHOLD_PATH = (
    PROJECT_ROOT
    / "configs"
    / "bottle_pixel_threshold_7x7.json"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "test"
)

GROUND_TRUTH_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "ground_truth"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR
    / "uncertainty_localization_overlap.csv"
)

TARGET_IMAGES = [
    "002.png",
    "011.png",
    "012.png",
    "019.png",
]

GAUSSIAN_KERNEL = (7, 7)
GAUSSIAN_SIGMA = 1.5


# --------------------------------------------------
# ROC-AUC WITHOUT EXTERNAL METRIC LIBRARIES
# --------------------------------------------------

def calculate_roc_auc(labels, scores):
    """
    Calculate binary ROC-AUC using average ranks.

    This implementation handles tied anomaly scores.
    """

    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)

    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))

    if positive_count == 0 or negative_count == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]

    ranks = np.empty(
        len(scores),
        dtype=np.float64,
    )

    index = 0

    while index < len(sorted_scores):

        end = index + 1

        while (
            end < len(sorted_scores)
            and sorted_scores[end] == sorted_scores[index]
        ):
            end += 1

        # Average of one-based ranks for tied values.
        average_rank = (
            (index + 1) + end
        ) / 2.0

        ranks[order[index:end]] = average_rank

        index = end

    positive_rank_sum = float(
        np.sum(ranks[labels == 1])
    )

    auc = (
        positive_rank_sum
        - positive_count * (positive_count + 1) / 2.0
    ) / (
        positive_count * negative_count
    )

    return float(auc)


# --------------------------------------------------
# LOAD GROUND-TRUTH MASK
# --------------------------------------------------

def load_ground_truth(category, image_name):

    mask_path = (
        GROUND_TRUTH_DIR
        / category
        / f"{Path(image_name).stem}_mask.png"
    )

    if not mask_path.is_file():
        raise FileNotFoundError(
            f"Ground-truth mask not found: {mask_path}"
        )

    with Image.open(mask_path) as opened_mask:

        mask = opened_mask.convert("L")

        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )

        mask_array = np.asarray(mask)

    return (mask_array > 0).astype(np.uint8)


# --------------------------------------------------
# EXTRACT ANOMALY MAP
# --------------------------------------------------

@torch.no_grad()
def generate_anomaly_map(
    image_path,
    processor,
    scorer,
    transform,
):

    with Image.open(image_path) as opened_image:
        original_image = opened_image.convert("RGB")

    input_tensor = transform(
        original_image
    ).unsqueeze(0).to(DEVICE)

    feature_map = processor(input_tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    patch_scores = scorer.score_patches(patches)

    anomaly_map = patch_scores.reshape(
        1, 1, height, width
    )

    anomaly_map = F.interpolate(
        anomaly_map,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    anomaly_map = (
        anomaly_map
        .squeeze()
        .cpu()
        .numpy()
    )

    smoothed_map = cv2.GaussianBlur(
        anomaly_map,
        GAUSSIAN_KERNEL,
        sigmaX=GAUSSIAN_SIGMA,
    )

    return smoothed_map, (height, width)


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    print("=" * 70)
    print("PROMETHEUS-X | UNCERTAINTY LOCALIZATION OVERLAP")
    print("=" * 70)

    required_paths = [
        MEMORY_BANK_PATH,
        PIXEL_THRESHOLD_PATH,
        TEST_DIR,
        GROUND_TRUTH_DIR,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    with open(
        PIXEL_THRESHOLD_PATH,
        "r",
        encoding="utf-8",
    ) as config_file:

        threshold_config = json.load(config_file)

    pixel_threshold = float(
        threshold_config["pixel_threshold"]
    )

    print(f"\nPixel threshold: {pixel_threshold:.6f}")
    print(f"Gaussian kernel: {GAUSSIAN_KERNEL}")
    print(f"Gaussian sigma: {GAUSSIAN_SIGMA}")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    records = []

    # --------------------------------------------------
    # PROCESS FOUR CONTAMINATION IMAGES
    # --------------------------------------------------

    print("\nAnalyzing contamination images...\n")

    for index, image_name in enumerate(
        TARGET_IMAGES,
        start=1,
    ):

        category = "contamination"

        image_path = (
            TEST_DIR
            / category
            / image_name
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        anomaly_map, feature_shape = generate_anomaly_map(
            image_path,
            processor,
            scorer,
            transform,
        )

        ground_truth = load_ground_truth(
            category,
            image_name,
        )

        # Flatten the maps to compare defect and background pixels.
        defect_scores = anomaly_map[ground_truth == 1]
        background_scores = anomaly_map[ground_truth == 0]

        if (
            len(defect_scores) == 0
            or len(background_scores) == 0
        ):
            raise RuntimeError(
                f"Invalid ground-truth mask for {image_name}"
            )

        labels = ground_truth.flatten()
        scores = anomaly_map.flatten()

        predicted_mask = (
            anomaly_map > pixel_threshold
        )

        defect_pixel_recall = float(
            np.mean(
                predicted_mask[ground_truth == 1]
            )
        )

        auc = calculate_roc_auc(
            labels,
            scores,
        )

        record = {
            "image": image_name,
            "category": category,
            "feature_height": feature_shape[0],
            "feature_width": feature_shape[1],
            "ground_truth_defect_pixels": len(defect_scores),
            "background_pixels": len(background_scores),
            "mean_defect_score": float(
                np.mean(defect_scores)
            ),
            "mean_background_score": float(
                np.mean(background_scores)
            ),
            "median_defect_score": float(
                np.median(defect_scores)
            ),
            "median_background_score": float(
                np.median(background_scores)
            ),
            "defect_p90_score": float(
                np.percentile(defect_scores, 90)
            ),
            "background_p90_score": float(
                np.percentile(background_scores, 90)
            ),
            "pixel_threshold": pixel_threshold,
            "defect_pixel_recall": defect_pixel_recall,
            "pixel_roc_auc": auc,
        }

        records.append(record)

        print(
            f"[{index}/4] {image_name}"
        )

        print(
            f"  Mean defect score: "
            f"{record['mean_defect_score']:.6f}"
        )

        print(
            f"  Mean background score: "
            f"{record['mean_background_score']:.6f}"
        )

        print(
            f"  Defect pixel recall: "
            f"{defect_pixel_recall:.4f}"
        )

        print(
            f"  Pixel ROC-AUC: {auc:.4f}"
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
    # SUMMARY TABLE
    # --------------------------------------------------

    print("\n" + "=" * 90)
    print("CONTAMINATION PIXEL SEPARATION RESULTS")
    print("=" * 90)

    print(
        f"{'Image':<12}"
        f"{'Defect Mean':>15}"
        f"{'Background Mean':>18}"
        f"{'Recall':>12}"
        f"{'ROC-AUC':>12}"
    )

    print("-" * 69)

    for record in records:

        print(
            f"{record['image']:<12}"
            f"{record['mean_defect_score']:>15.6f}"
            f"{record['mean_background_score']:>18.6f}"
            f"{record['defect_pixel_recall']:>12.4f}"
            f"{record['pixel_roc_auc']:>12.4f}"
        )

    print("\nDetailed CSV saved:")
    print(OUTPUT_CSV)

    print("\nAnalysis completed.")
    print("=" * 70)

    print(
        "Note: These are four selected test images. "
        "Do not use these results to tune thresholds."
    )


if __name__ == "__main__":
    main()
