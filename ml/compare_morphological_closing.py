
import sys
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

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

THRESHOLD_PATH = (
    PROJECT_ROOT / "configs" / "bottle_pixel_threshold_7x7.json"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")

GAUSSIAN_KERNEL = (7, 7)
GAUSSIAN_SIGMA = 1.5

MORPH_KERNEL_SIZE = (5, 5)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 65)
    print("PROMETHEUS-X | MORPHOLOGICAL CLOSING VISUALIZATION")
    print("=" * 65)

    for path in [
        IMAGE_PATH,
        MASK_PATH,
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

    original_image = Image.open(
        IMAGE_PATH
    ).convert("RGB")

    display_image = original_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    input_tensor = transform(
        original_image
    ).unsqueeze(0).to(DEVICE)

    feature_processor = FeatureProcessor().to(DEVICE)
    feature_processor.eval()

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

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

    smoothed_map = cv2.GaussianBlur(
        anomaly_map,
        GAUSSIAN_KERNEL,
        sigmaX=GAUSSIAN_SIGMA,
    )

    initial_mask = (
        smoothed_map > threshold
    ).astype(np.uint8)

    morph_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        MORPH_KERNEL_SIZE,
    )

    predicted_mask = cv2.morphologyEx(
        initial_mask,
        cv2.MORPH_CLOSE,
        morph_kernel,
    )

    ground_truth = Image.open(
        MASK_PATH
    ).convert("L")

    ground_truth = ground_truth.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST,
    )

    ground_truth_mask = (
        np.array(ground_truth) > 0
    ).astype(np.uint8)

    tp = int(
        np.logical_and(
            predicted_mask == 1,
            ground_truth_mask == 1,
        ).sum()
    )

    fp = int(
        np.logical_and(
            predicted_mask == 1,
            ground_truth_mask == 0,
        ).sum()
    )

    fn = int(
        np.logical_and(
            predicted_mask == 0,
            ground_truth_mask == 1,
        ).sum()
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn else 0.0
    )

    image = np.array(display_image)

    heatmap_uint8 = cv2.normalize(
        smoothed_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    ).astype(np.uint8)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB,
    )

    overlay = cv2.addWeighted(
        image,
        0.55,
        colored_heatmap,
        0.45,
        0,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    images_to_save = {
        "closing_original.png": image,
        "closing_heatmap.png": colored_heatmap,
        "closing_overlay.png": overlay,
        "closing_ground_truth.png": ground_truth_mask * 255,
        "closing_predicted_mask.png": predicted_mask * 255,
    }

    for filename, output_image in images_to_save.items():

        output_path = OUTPUT_DIR / filename

        plt.imsave(
            output_path,
            output_image,
            cmap="gray" if output_image.ndim == 2 else None,
        )

        print(f"Saved: {output_path}")

    print("\n" + "=" * 65)
    print("MORPHOLOGICAL CLOSING VISUALIZATION METRICS")
    print("=" * 65)

    print(f"Feature map: {height}x{width}")
    print(f"Display map: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"IoU: {iou:.4f}")

    print("\nVisualization completed.")


if __name__ == "__main__":
    main()
