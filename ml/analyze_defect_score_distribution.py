
import json
from pathlib import Path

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


def print_distribution(name, scores):

    print(f"\n{name}")
    print("-" * 55)

    if scores.size == 0:
        print("No pixels available.")
        return

    print(f"Pixel count: {scores.size}")
    print(f"Minimum:     {np.min(scores):.6f}")
    print(f"Maximum:     {np.max(scores):.6f}")
    print(f"Mean:        {np.mean(scores):.6f}")
    print(f"Median:      {np.median(scores):.6f}")

    print("\nPercentiles:")

    for percentile in (50, 75, 90, 95, 99, 99.9):
        value = np.percentile(scores, percentile)
        print(f"{percentile:5.1f}%: {value:.6f}")


def main():

    print("=" * 65)
    print("PROMETHEUS-X | DEFECT SCORE DISTRIBUTION ANALYSIS")
    print("=" * 65)

    required_files = [
        IMAGE_PATH,
        MASK_PATH,
        MEMORY_BANK_PATH,
        THRESHOLD_PATH,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    threshold = load_threshold()
    memory_bank = load_memory_bank()

    print(f"\nPixel threshold: {threshold:.6f}")
    print(f"Memory bank shape: {memory_bank.shape}")

    image = Image.open(IMAGE_PATH).convert("RGB")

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

    ground_truth = np.array(
        Image.open(MASK_PATH)
        .convert("L")
        .resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )
    )

    defect_mask = ground_truth > 0
    normal_mask = ~defect_mask

    defect_scores = anomaly_map[defect_mask]
    normal_scores = anomaly_map[normal_mask]

    print(f"\nFeature map: {feature_height} x {feature_width}")
    print(f"Pixel map: {IMAGE_SIZE} x {IMAGE_SIZE}")

    print_distribution("ACTUAL DEFECT PIXEL SCORES", defect_scores)
    print_distribution("NORMAL PIXEL SCORES", normal_scores)

    detected_defect_pixels = np.sum(defect_scores > threshold)
    missed_defect_pixels = np.sum(defect_scores <= threshold)

    false_positive_pixels = np.sum(normal_scores > threshold)
    true_negative_pixels = np.sum(normal_scores <= threshold)

    defect_recall = (
        detected_defect_pixels / defect_scores.size
        if defect_scores.size else 0.0
    )

    normal_false_positive_rate = (
        false_positive_pixels / normal_scores.size
        if normal_scores.size else 0.0
    )

    print("\nTHRESHOLD ANALYSIS")
    print("-" * 55)
    print(f"Threshold: {threshold:.6f}")

    print(f"Detected defect pixels: {detected_defect_pixels}")
    print(f"Missed defect pixels:   {missed_defect_pixels}")
    print(f"False positive pixels:  {false_positive_pixels}")
    print(f"True negative pixels:   {true_negative_pixels}")

    print(f"\nDefect pixel recall: {defect_recall:.4f}")
    print(
        "Normal pixel false-positive rate: "
        f"{normal_false_positive_rate:.4f}"
    )

    print("\nANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
