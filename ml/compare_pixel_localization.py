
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

PIXEL_THRESHOLD_PATH = (
    PROJECT_ROOT / "configs" / "bottle_pixel_threshold.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")


def load_pixel_threshold():

    with open(PIXEL_THRESHOLD_PATH, "r", encoding="utf-8") as file:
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
        raise TypeError("Memory bank file does not contain a tensor.")

    return checkpoint.float()


def main():

    print("=" * 65)
    print("PROMETHEUS-X | PIXEL THRESHOLD LOCALIZATION VISUALIZATION")
    print("=" * 65)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Test image not found: {IMAGE_PATH}")

    if not MASK_PATH.exists():
        raise FileNotFoundError(f"Ground-truth mask not found: {MASK_PATH}")

    threshold = load_pixel_threshold()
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

        # FeatureProcessor accepts the input image directly.
        combined_features = processor(input_tensor)

        feature_height = combined_features.shape[2]
        feature_width = combined_features.shape[3]

        patch_features = combined_features.permute(
            0, 2, 3, 1
        ).reshape(
            -1,
            combined_features.shape[1],
        )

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

        anomaly_map = anomaly_map.unsqueeze(0).unsqueeze(0)

        anomaly_map = F.interpolate(
            anomaly_map,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        anomaly_map = anomaly_map.squeeze().cpu().numpy()

    predicted_mask = (anomaly_map > threshold).astype(np.uint8)

    ground_truth = np.array(
        Image.open(MASK_PATH)
        .convert("L")
        .resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST,
        )
    )

    ground_truth_mask = (ground_truth > 0).astype(np.uint8)

    intersection = np.logical_and(
        predicted_mask,
        ground_truth_mask,
    ).sum()

    union = np.logical_or(
        predicted_mask,
        ground_truth_mask,
    ).sum()

    iou = intersection / union if union else 0.0

    display_image = cv2.resize(
        original,
        (IMAGE_SIZE, IMAGE_SIZE),
    )

    heatmap = cv2.applyColorMap(
        cv2.normalize(
            anomaly_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8),
        cv2.COLORMAP_JET,
    )

    display_bgr = cv2.cvtColor(
        display_image,
        cv2.COLOR_RGB2BGR,
    )

    overlay = cv2.addWeighted(
        display_bgr,
        0.60,
        heatmap,
        0.40,
        0,
    )

    ground_truth_display = ground_truth_mask * 255
    predicted_display = predicted_mask * 255

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "pixel_comparison_original.png": display_bgr,
        "pixel_comparison_heatmap.png": heatmap,
        "pixel_comparison_overlay.png": overlay,
        "pixel_comparison_ground_truth.png": ground_truth_display,
        "pixel_comparison_predicted_mask.png": predicted_display,
    }

    for filename, output_image in outputs.items():

        output_path = OUTPUT_DIR / filename
        success = cv2.imwrite(str(output_path), output_image)

        if not success:
            raise RuntimeError(f"Could not save image: {output_path}")

        print(f"Saved: {output_path}")

    print("\nLOCALIZATION RESULT")
    print("-" * 45)
    print(f"Feature map: {feature_height} x {feature_width}")
    print(f"Display map: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Pixel threshold: {threshold:.6f}")
    print(f"Image IoU: {iou:.4f}")

    print("\nVisualization completed.")


if __name__ == "__main__":
    main()
