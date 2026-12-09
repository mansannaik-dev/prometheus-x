
import sys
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

SPLIT_PATH = (
    PROJECT_ROOT / "configs" / "bottle_calibration_split.json"
)

MEMORY_BANK_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "configs" / "bottle_pixel_threshold_7x7.json"
)

DATASET_DIR = PROJECT_ROOT / "data" / "bottle"

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

GAUSSIAN_KERNEL = (7, 7)
GAUSSIAN_SIGMA = 1.5

CALIBRATION_PERCENTILE = 99.99


# --------------------------------------------------
# MAIN CALIBRATION
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 65)
    print("PROMETHEUS-X | 7x7 SMOOTHED PIXEL THRESHOLD CALIBRATION")
    print("=" * 65)

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(SPLIT_PATH)

    if not MEMORY_BANK_PATH.exists():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    with open(
        SPLIT_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        split_config = json.load(file)

    calibration_images = split_config["calibration_images"]

    print(f"Calibration images: {len(calibration_images)}")
    print(f"Gaussian kernel: {GAUSSIAN_KERNEL}")
    print(f"Gaussian sigma: {GAUSSIAN_SIGMA}")
    print(f"Percentile: {CALIBRATION_PERCENTILE}")

    feature_processor = FeatureProcessor().to(DEVICE)
    feature_processor.eval()

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    image_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    normal_pixel_scores = []

    for index, image_name in enumerate(
        calibration_images,
        start=1,
    ):

        image_path = (
            DATASET_DIR / "train" / "good" / image_name
        )

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = Image.open(image_path).convert("RGB")

        input_tensor = image_transform(image)
        input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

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

        anomaly_map = anomaly_map.squeeze().cpu().numpy()

        smoothed_map = cv2.GaussianBlur(
            anomaly_map,
            GAUSSIAN_KERNEL,
            sigmaX=GAUSSIAN_SIGMA,
        )

        normal_pixel_scores.append(
            smoothed_map.reshape(-1)
        )

        if index % 5 == 0 or index == len(calibration_images):
            print(
                f"Processed {index}/{len(calibration_images)}"
            )

    all_scores = np.concatenate(normal_pixel_scores)

    threshold = float(
        np.percentile(
            all_scores,
            CALIBRATION_PERCENTILE,
        )
    )

    print("\n" + "=" * 65)
    print("7x7 PIXEL CALIBRATION RESULTS")
    print("=" * 65)

    print(f"Total normal pixels: {len(all_scores)}")
    print(f"Minimum score: {all_scores.min():.6f}")
    print(f"Maximum score: {all_scores.max():.6f}")

    print(
        f"{CALIBRATION_PERCENTILE}th percentile threshold: "
        f"{threshold:.6f}"
    )

    config = {
        "dataset": "MVTec AD Bottle",
        "method": "Normal-only smoothed pixel threshold calibration",
        "pixel_threshold": threshold,
        "percentile": CALIBRATION_PERCENTILE,
        "calibration_images": len(calibration_images),
        "total_normal_pixels": int(len(all_scores)),
        "smoothing": {
            "method": "GaussianBlur",
            "kernel": list(GAUSSIAN_KERNEL),
            "sigma": GAUSSIAN_SIGMA,
        },
        "memory_bank": str(MEMORY_BANK_PATH),
        "image_size": IMAGE_SIZE,
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(config, file, indent=4)

    print(f"\nConfiguration saved: {OUTPUT_PATH}")
    print("\n7x7 pixel threshold calibration completed.")


if __name__ == "__main__":
    main()
