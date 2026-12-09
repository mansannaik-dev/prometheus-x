
import sys
import json
from pathlib import Path

import cv2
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

TRAIN_DIR = (
    PROJECT_ROOT / "data" / "bottle" / "train" / "good"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "configs"
    / "bottle_pixel_threshold_smoothed.json"
)

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

PIXEL_PERCENTILE = 99.99

# Gaussian smoothing parameters
GAUSSIAN_KERNEL = (5, 5)
GAUSSIAN_SIGMA = 1.0


# --------------------------------------------------
# MAIN CALIBRATION
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 65)
    print("PROMETHEUS-X | SMOOTHED PIXEL THRESHOLD CALIBRATION")
    print("=" * 65)

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(SPLIT_PATH)

    if not MEMORY_BANK_PATH.exists():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    calibration_images = split_data["calibration_images"]

    if not calibration_images:
        raise ValueError("No calibration images found.")

    print("Calibration images:", len(calibration_images))
    print("Gaussian kernel:", GAUSSIAN_KERNEL)
    print("Gaussian sigma:", GAUSSIAN_SIGMA)

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    all_pixel_scores = []

    print("\nExtracting and smoothing normal pixel scores...")

    for index, image_name in enumerate(
        calibration_images, start=1
    ):

        image_path = TRAIN_DIR / image_name

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = Image.open(image_path).convert("RGB")

        input_tensor = transform(image)
        input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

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

        # Resize to match the localization evaluation.
        anomaly_map = F.interpolate(
            anomaly_map,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        anomaly_map = anomaly_map.squeeze().cpu().numpy()

        # Apply Gaussian smoothing to the resized anomaly map.
        smoothed_map = cv2.GaussianBlur(
            anomaly_map,
            GAUSSIAN_KERNEL,
            sigmaX=GAUSSIAN_SIGMA,
        )

        pixel_scores = torch.from_numpy(
            smoothed_map.copy()
        ).reshape(-1)

        all_pixel_scores.append(pixel_scores)

        if index % 5 == 0 or index == len(calibration_images):
            print(
                f"Processed {index}/{len(calibration_images)} images"
            )

    # Combine all smoothed normal pixel scores.
    all_pixel_scores = torch.cat(all_pixel_scores)

    threshold = torch.quantile(
        all_pixel_scores,
        PIXEL_PERCENTILE / 100.0,
    ).item()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    threshold_data = {
        "dataset": "MVTec AD Bottle",
        "method": (
            "Percentile of Gaussian-smoothed pixel anomaly "
            "scores from normal calibration images"
        ),
        "percentile": PIXEL_PERCENTILE,
        "pixel_threshold": threshold,
        "calibration_image_count": len(calibration_images),
        "calibration_pixel_count": int(
            all_pixel_scores.numel()
        ),
        "memory_bank_path": (
            "models/bottle_memory_bank_calibrated.pt"
        ),
        "feature_dimension": 256,
        "output_image_size": IMAGE_SIZE,
        "smoothing": {
            "method": "GaussianBlur",
            "kernel": list(GAUSSIAN_KERNEL),
            "sigma": GAUSSIAN_SIGMA,
        },
        "random_seed": split_data["random_seed"],
        "note": (
            "Exploratory smoothed pixel threshold. "
            "The same smoothing parameters must be used "
            "during defect localization evaluation."
        ),
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            threshold_data,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("SMOOTHED PIXEL CALIBRATION SUMMARY")
    print("=" * 65)

    print("Calibration images:", len(calibration_images))
    print("Total normal pixels:", all_pixel_scores.numel())

    print(
        "Minimum smoothed score:",
        round(all_pixel_scores.min().item(), 6),
    )

    print(
        "Maximum smoothed score:",
        round(all_pixel_scores.max().item(), 6),
    )

    print(
        f"{PIXEL_PERCENTILE}th percentile threshold:",
        round(threshold, 6),
    )

    print("\nConfiguration saved:")
    print(OUTPUT_PATH)

    print("\nSmoothed pixel calibration completed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
