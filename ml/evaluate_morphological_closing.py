
import sys
import json
import csv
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

DATASET_DIR = PROJECT_ROOT / "data" / "bottle"

MEMORY_BANK_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)

THRESHOLD_PATH = (
    PROJECT_ROOT / "configs" / "bottle_pixel_threshold_7x7.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "localization_morphological_closing.csv"
)

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

GAUSSIAN_KERNEL = (7, 7)
GAUSSIAN_SIGMA = 1.5

MORPH_KERNEL_SIZE = (5, 5)


# --------------------------------------------------
# IMAGE TRANSFORM
# --------------------------------------------------

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


# --------------------------------------------------
# GROUND-TRUTH MASK
# --------------------------------------------------

def load_ground_truth_mask(category, image_name):

    if category == "good":
        return np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8,
        )

    mask_name = Path(image_name).stem + "_mask.png"

    mask_path = (
        DATASET_DIR
        / "ground_truth"
        / category
        / mask_name
    )

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    mask = Image.open(mask_path).convert("L")

    mask = mask.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST,
    )

    return (
        np.array(mask) > 0
    ).astype(np.uint8)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(tp, tn, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn
        else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tp + tn + fp + fn
        else 0.0
    )

    return precision, recall, f1, iou, accuracy


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 65)
    print("PROMETHEUS-X | MORPHOLOGICAL CLOSING EVALUATION")
    print("=" * 65)

    for path in [
        MEMORY_BANK_PATH,
        THRESHOLD_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        config = json.load(file)

    threshold = float(config["pixel_threshold"])

    print(f"Pixel threshold: {threshold:.6f}")
    print(f"Gaussian kernel: {GAUSSIAN_KERNEL}")
    print(f"Gaussian sigma: {GAUSSIAN_SIGMA}")
    print(f"Morphological kernel: {MORPH_KERNEL_SIZE}")

    morph_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        MORPH_KERNEL_SIZE,
    )

    feature_processor = FeatureProcessor().to(DEVICE)
    feature_processor.eval()

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    categories = [
        "good",
        "broken_large",
        "broken_small",
        "contamination",
    ]

    total_tp = 0
    total_tn = 0
    total_fp = 0
    total_fn = 0

    rows = []

    for category in categories:

        category_dir = DATASET_DIR / "test" / category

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

            input_tensor = image_transform(
                image
            ).unsqueeze(0).to(DEVICE)

            feature_map = feature_processor(input_tensor)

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
                anomaly_map.squeeze().cpu().numpy()
            )

            # Apply the existing 7x7 Gaussian smoothing.
            smoothed_map = cv2.GaussianBlur(
                anomaly_map,
                GAUSSIAN_KERNEL,
                sigmaX=GAUSSIAN_SIGMA,
            )

            # Apply the existing calibrated pixel threshold.
            initial_mask = (
                smoothed_map > threshold
            ).astype(np.uint8)

            # Apply morphological closing.
            predicted_mask = cv2.morphologyEx(
                initial_mask,
                cv2.MORPH_CLOSE,
                morph_kernel,
            )

            ground_truth = load_ground_truth_mask(
                category,
                image_path.name,
            )

            tp = int(
                np.logical_and(
                    predicted_mask == 1,
                    ground_truth == 1,
                ).sum()
            )

            tn = int(
                np.logical_and(
                    predicted_mask == 0,
                    ground_truth == 0,
                ).sum()
            )

            fp = int(
                np.logical_and(
                    predicted_mask == 1,
                    ground_truth == 0,
                ).sum()
            )

            fn = int(
                np.logical_and(
                    predicted_mask == 0,
                    ground_truth == 1,
                ).sum()
            )

            total_tp += tp
            total_tn += tn
            total_fp += fp
            total_fn += fn

            rows.append({
                "category": category,
                "image": image_path.name,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
            })

            if index % 5 == 0 or index == len(image_paths):
                print(
                    f"Processed {index}/{len(image_paths)}"
                )

    precision, recall, f1, iou, accuracy = (
        calculate_metrics(
            total_tp,
            total_tn,
            total_fp,
            total_fn,
        )
    )

    print("\n" + "=" * 65)
    print("MORPHOLOGICAL CLOSING RESULTS")
    print("=" * 65)

    print(f"TP: {total_tp}")
    print(f"TN: {total_tn}")
    print(f"FP: {total_fp}")
    print(f"FN: {total_fn}")

    print("\nPIXEL-LEVEL METRICS")
    print("-" * 50)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"IoU:       {iou:.4f}")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "image",
                "TP",
                "TN",
                "FP",
                "FN",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved: {OUTPUT_PATH}")
    print("\nMorphological closing evaluation completed.")


if __name__ == "__main__":
    main()

