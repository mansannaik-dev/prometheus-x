
import sys
import csv
import json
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

DATASET_DIR = PROJECT_ROOT / "data" / "bottle" / "test"
MASK_DIR = PROJECT_ROOT / "data" / "bottle" / "ground_truth"

MEMORY_BANK_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)

THRESHOLD_PATH = (
    PROJECT_ROOT / "configs"
    / "bottle_pixel_threshold_smoothed.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

CATEGORIES = [
    "good",
    "broken_large",
    "broken_small",
    "contamination",
]

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

# These must match calibration exactly.
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 1.0

OUTPUT_CSV = (
    OUTPUT_DIR / "localization_smoothed_results.csv"
)


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 65)
    print("PROMETHEUS-X | SMOOTHED LOCALIZATION EVALUATION")
    print("=" * 65)

    required_files = [
        MEMORY_BANK_PATH,
        THRESHOLD_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(path)

    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        threshold_config = json.load(file)

    threshold = float(
        threshold_config["pixel_threshold"]
    )

    print(f"Pixel threshold: {threshold:.6f}")
    print(f"Gaussian kernel: {GAUSSIAN_KERNEL}")
    print(f"Gaussian sigma: {GAUSSIAN_SIGMA}")

    feature_processor = FeatureProcessor().to(DEVICE)
    feature_processor.eval()

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    image_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    total_images = 0
    images_with_masks = 0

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
            fieldnames=[
                "image",
                "category",
                "ground_truth_pixels",
                "predicted_anomaly_pixels",
                "true_positive_pixels",
                "false_positive_pixels",
                "false_negative_pixels",
                "iou",
            ],
        )

        writer.writeheader()

        for category in CATEGORIES:

            category_dir = DATASET_DIR / category

            if not category_dir.exists():
                raise FileNotFoundError(category_dir)

            image_paths = sorted(
                category_dir.glob("*.png")
            )

            print(f"\nEvaluating: {category}")
            print(f"Images: {len(image_paths)}")

            for index, image_path in enumerate(
                image_paths,
                start=1,
            ):

                image = Image.open(
                    image_path
                ).convert("RGB")

                input_tensor = image_transform(image)
                input_tensor = (
                    input_tensor.unsqueeze(0).to(DEVICE)
                )

                # Extract high-resolution features.
                feature_map = feature_processor(
                    input_tensor
                )

                _, channels, height, width = feature_map.shape

                patches = (
                    feature_map
                    .permute(0, 2, 3, 1)
                    .reshape(-1, channels)
                )

                # Generate patch anomaly scores.
                patch_scores = scorer.score_patches(
                    patches
                )

                anomaly_map = patch_scores.reshape(
                    1, 1, height, width
                )

                # Resize to 224 x 224.
                anomaly_map = F.interpolate(
                    anomaly_map,
                    size=(IMAGE_SIZE, IMAGE_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )

                anomaly_map = (
                    anomaly_map.squeeze().cpu().numpy()
                )

                # Apply exactly the same smoothing as calibration.
                smoothed_map = cv2.GaussianBlur(
                    anomaly_map,
                    GAUSSIAN_KERNEL,
                    sigmaX=GAUSSIAN_SIGMA,
                )

                predicted_mask = (
                    smoothed_map > threshold
                )

                # Load ground-truth mask.
                if category == "good":

                    actual_mask = np.zeros(
                        (IMAGE_SIZE, IMAGE_SIZE),
                        dtype=bool,
                    )

                else:

                    mask_path = (
                        MASK_DIR
                        / category
                        / f"{image_path.stem}_mask.png"
                    )

                    if not mask_path.exists():
                        raise FileNotFoundError(mask_path)

                    mask_image = Image.open(
                        mask_path
                    ).convert("L")

                    mask_image = mask_image.resize(
                        (IMAGE_SIZE, IMAGE_SIZE),
                        Image.Resampling.NEAREST,
                    )

                    actual_mask = (
                        np.array(mask_image) > 0
                    )

                    images_with_masks += 1

                # Pixel confusion counts.
                image_tp = int(
                    np.logical_and(
                        actual_mask,
                        predicted_mask,
                    ).sum()
                )

                image_fp = int(
                    np.logical_and(
                        ~actual_mask,
                        predicted_mask,
                    ).sum()
                )

                image_fn = int(
                    np.logical_and(
                        actual_mask,
                        ~predicted_mask,
                    ).sum()
                )

                image_tn = int(
                    np.logical_and(
                        ~actual_mask,
                        ~predicted_mask,
                    ).sum()
                )

                tp += image_tp
                fp += image_fp
                fn += image_fn
                tn += image_tn

                union = (
                    image_tp + image_fp + image_fn
                )

                image_iou = (
                    image_tp / union
                    if union > 0 else 1.0
                )

                writer.writerow({
                    "image": image_path.name,
                    "category": category,
                    "ground_truth_pixels": int(
                        actual_mask.sum()
                    ),
                    "predicted_anomaly_pixels": int(
                        predicted_mask.sum()
                    ),
                    "true_positive_pixels": image_tp,
                    "false_positive_pixels": image_fp,
                    "false_negative_pixels": image_fn,
                    "iou": round(image_iou, 6),
                })

                total_images += 1

                if (
                    index % 5 == 0
                    or index == len(image_paths)
                ):
                    print(
                        f"Processed {index}/{len(image_paths)}"
                    )

    # --------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------

    total_pixels = tp + fp + tn + fn

    accuracy = (
        (tp + tn) / total_pixels
        if total_pixels else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) else 0.0
    )

    print("\n" + "=" * 65)
    print("SMOOTHED PIXEL EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Total evaluated images: {total_images}")
    print(f"Images with defect masks: {images_with_masks}")
    print(f"Image size: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Pixel threshold: {threshold:.6f}")

    print("\nPIXEL-LEVEL CONFUSION COUNTS")
    print(f"True Positives  (TP): {tp}")
    print(f"True Negatives  (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")

    print("\nPIXEL-LEVEL METRICS")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"IoU:       {iou:.4f}")

    print(f"\nDetailed results saved: {OUTPUT_CSV}")
    print("\nSmoothed localization evaluation completed.")


if __name__ == "__main__":
    main()
