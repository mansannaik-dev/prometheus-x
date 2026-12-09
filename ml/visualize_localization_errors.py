
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from feature_processing import FeatureProcessor


PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_PATH = (
    PROJECT_ROOT / "data" / "bottle" / "test"
    / "broken_large" / "000.png"
)

MASK_PATH = (
    PROJECT_ROOT / "data" / "bottle" / "ground_truth"
    / "broken_large" / "000_mask.png"
)

MEMORY_BANK_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)

THRESHOLD_PATH = (
    PROJECT_ROOT / "configs" / "bottle_pixel_threshold.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")


def load_threshold():

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    return float(config["pixel_threshold"])


def load_memory_bank():

    checkpoint = torch.load(
        MEMORY_BANK_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    if isinstance(checkpoint, dict):
        for key in ("memory_bank", "features", "bank"):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break

    if not isinstance(checkpoint, torch.Tensor):
        raise TypeError("Invalid memory bank format.")

    return checkpoint.float()


def main():

    print("=" * 65)
    print("PROMETHEUS-X | LOCALIZATION ERROR ANALYSIS")
    print("=" * 65)

    for path in (IMAGE_PATH, MASK_PATH, MEMORY_BANK_PATH, THRESHOLD_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    threshold = load_threshold()
    memory_bank = load_memory_bank()

    print(f"\nPixel threshold: {threshold:.6f}")
    print(f"Memory bank shape: {memory_bank.shape}")

    image = Image.open(IMAGE_PATH).convert("RGB")
    original = np.array(image)

    preprocess = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    with torch.no_grad():

        combined_features = processor(input_tensor)

        feature_height = combined_features.shape[2]
        feature_width = combined_features.shape[3]

        patch_features = combined_features.permute(
            0, 2, 3, 1
        ).reshape(-1, combined_features.shape[1])

        patch_features = F.normalize(
            patch_features,
            p=2,
            dim=1,
        )

        normalized_bank = F.normalize(
            memory_bank,
            p=2,
            dim=1,
        )

        similarity = torch.mm(
            patch_features,
            normalized_bank.T,
        )

        patch_scores = 1.0 - similarity.max(dim=1).values

        anomaly_map = patch_scores.reshape(
            feature_height,
            feature_width,
        )

        anomaly_map = F.interpolate(
            anomaly_map.unsqueeze(0).unsqueeze(0),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        anomaly_map = anomaly_map.squeeze().cpu().numpy()

    predicted_mask = anomaly_map > threshold

    ground_truth = np.array(
        Image.open(MASK_PATH)
        .convert("L")
        .resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )
    )

    actual_mask = ground_truth > 0

    # Pixel-wise classification
    true_positive = predicted_mask & actual_mask
    false_positive = predicted_mask & ~actual_mask
    false_negative = ~predicted_mask & actual_mask
    true_negative = ~predicted_mask & ~actual_mask

    tp = int(true_positive.sum())
    fp = int(false_positive.sum())
    fn = int(false_negative.sum())
    tn = int(true_negative.sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0

    # Color map: green = TP, red = FP, blue = FN.
    error_map = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8,
    )

    error_map[true_positive] = (0, 255, 0)
    error_map[false_positive] = (0, 0, 255)
    error_map[false_negative] = (255, 0, 0)

    original_resized = cv2.resize(
        original,
        (IMAGE_SIZE, IMAGE_SIZE),
    )

    original_bgr = cv2.cvtColor(
        original_resized,
        cv2.COLOR_RGB2BGR,
    )

    error_overlay = cv2.addWeighted(
        original_bgr,
        0.60,
        error_map,
        0.70,
        0,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    error_map_path = OUTPUT_DIR / "localization_error_map.png"
    overlay_path = OUTPUT_DIR / "localization_error_overlay.png"

    cv2.imwrite(str(error_map_path), error_map)
    cv2.imwrite(str(overlay_path), error_overlay)

    print("\nPIXEL ERROR COUNTS")
    print("-" * 45)
    print(f"True Positive  (Green): {tp}")
    print(f"False Positive (Red):   {fp}")
    print(f"False Negative (Blue):  {fn}")
    print(f"True Negative:          {tn}")

    print("\nLOCALIZATION METRICS")
    print("-" * 45)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"IoU:       {iou:.4f}")

    print("\nVISUALIZATION FILES")
    print("-" * 45)
    print(f"Error map: {error_map_path}")
    print(f"Overlay:   {overlay_path}")

    print("\nCOLOR LEGEND")
    print("Green = Correctly detected defect")
    print("Red   = Incorrectly detected defect")
    print("Blue  = Missed defect region")

    print("\nError analysis completed.")


if __name__ == "__main__":
    main()
