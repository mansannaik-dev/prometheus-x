
import sys
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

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

THRESHOLD_CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "bottle_threshold.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224


# --------------------------------------------------
# LOAD CALIBRATED THRESHOLD
# --------------------------------------------------

def load_threshold():

    if not THRESHOLD_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Threshold configuration not found: "
            f"{THRESHOLD_CONFIG_PATH}"
        )

    with open(THRESHOLD_CONFIG_PATH, "r") as file:
        config = json.load(file)

    threshold = float(config["threshold"])

    return threshold


# --------------------------------------------------
# GENERATE COMPARISON
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 60)
    print("PROMETHEUS-X | LOCALIZATION VISUAL COMPARISON")
    print("=" * 60)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Image not found: {IMAGE_PATH}"
        )

    if not MASK_PATH.exists():
        raise FileNotFoundError(
            f"Ground-truth mask not found: {MASK_PATH}"
        )

    if not MEMORY_BANK_PATH.exists():
        raise FileNotFoundError(
            f"Memory bank not found: {MEMORY_BANK_PATH}"
        )

    threshold = load_threshold()

    print(f"Calibrated threshold: {threshold:.6f}")

    image = Image.open(IMAGE_PATH).convert("RGB")
    ground_truth = Image.open(MASK_PATH).convert("L")

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    feature_processor = FeatureProcessor().to(DEVICE)
    feature_processor.eval()

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    # Extract features
    feature_map = feature_processor(input_tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    # Calculate anomaly scores
    patch_scores = scorer.score_patches(patches)

    anomaly_map = patch_scores.reshape(
        1, 1, height, width
    )

    anomaly_map = F.interpolate(
        anomaly_map,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )

    anomaly_map = anomaly_map.squeeze().cpu().numpy()

    # Normalize heatmap for display only
    normalized_map = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    colored_heatmap = cv2.applyColorMap(
        normalized_map,
        cv2.COLORMAP_JET
    )

    # Prepare original image
    original = cv2.cvtColor(
        np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE))),
        cv2.COLOR_RGB2BGR
    )

    overlay = cv2.addWeighted(
        original,
        0.60,
        colored_heatmap,
        0.40,
        0
    )

    # Prepare ground-truth mask
    ground_truth = ground_truth.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST
    )

    mask_array = np.array(ground_truth)
    mask_binary = (
        (mask_array > 0).astype(np.uint8) * 255
    )

    # Threshold-based prediction
    predicted_mask = (
        anomaly_map > threshold
    ).astype(np.uint8) * 255

    # Save comparison images
    outputs = {
        "comparison_original.png": original,
        "comparison_heatmap.png": colored_heatmap,
        "comparison_overlay.png": overlay,
        "comparison_ground_truth.png": mask_binary,
        "comparison_predicted_mask.png": predicted_mask
    }

    for filename, output_image in outputs.items():
        output_path = OUTPUT_DIR / filename

        if not cv2.imwrite(str(output_path), output_image):
            raise RuntimeError(
                f"Failed to save image: {output_path}"
            )

    # Calculate visual comparison statistics
    ground_truth_binary = mask_binary > 0
    prediction_binary = predicted_mask > 0

    intersection = np.logical_and(
        ground_truth_binary,
        prediction_binary
    ).sum()

    union = np.logical_or(
        ground_truth_binary,
        prediction_binary
    ).sum()

    image_iou = (
        intersection / union if union > 0 else 1.0
    )

    print("\nCOMPARISON RESULTS")
    print("-" * 40)
    print(f"Test image: {IMAGE_PATH.name}")
    print(f"Anomaly score: {patch_scores.max().item():.6f}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Feature map size: {height} x {width}")
    print(f"Display map size: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Image-level IoU: {image_iou:.4f}")

    print("\nSaved comparison images:")

    for filename in outputs:
        print(f"outputs/{filename}")

    print("\nLocalization comparison completed.")


if __name__ == "__main__":
    main()
