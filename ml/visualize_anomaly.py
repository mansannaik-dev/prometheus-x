
from pathlib import Path
import sys

import numpy as np
import torch
import cv2
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCORE_MAP_PATH = (
    PROJECT_ROOT / "outputs" / "anomaly_score_map.pt"
)

IMAGE_PATH = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "test"
    / "good"
    / "000.png"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"


def main():

    print("=" * 55)
    print("PROMETHEUS-X | HEATMAP VISUALIZATION")
    print("=" * 55)

    if not SCORE_MAP_PATH.exists():
        raise FileNotFoundError(
            f"Score map not found: {SCORE_MAP_PATH}"
        )

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Original image not found: {IMAGE_PATH}"
        )

    # Load original image
    original = Image.open(IMAGE_PATH).convert("RGB")
    original = np.array(original)

    # Load anomaly score map
    anomaly_map = torch.load(
        SCORE_MAP_PATH,
        map_location="cpu",
        weights_only=True,
    ).numpy()

    # Normalize scores for visualization
    normalized = (
        anomaly_map - anomaly_map.min()
    ) / (
        anomaly_map.max() - anomaly_map.min() + 1e-8
    )

    # Convert to 8-bit image
    heatmap_gray = (
        normalized * 255
    ).astype(np.uint8)

    # Resize heatmap to original dimensions
    heatmap_gray = cv2.resize(
        heatmap_gray,
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )

    # Apply color map
    heatmap_color = cv2.applyColorMap(
        heatmap_gray,
        cv2.COLORMAP_JET,
    )

    # Convert BGR to RGB
    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB,
    )

    # Overlay heatmap on original image
    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap_color,
        0.4,
        0,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save all visualizations
    original_output = OUTPUT_DIR / "original_bottle.png"
    heatmap_output = OUTPUT_DIR / "colored_anomaly_heatmap.png"
    overlay_output = OUTPUT_DIR / "anomaly_overlay.png"

    Image.fromarray(original).save(original_output)
    Image.fromarray(heatmap_color).save(heatmap_output)
    Image.fromarray(overlay).save(overlay_output)

    print("Original image saved:", original_output)
    print("Colored heatmap saved:", heatmap_output)
    print("Overlay saved:", overlay_output)

    print("\nVisualization completed successfully.")
    print("=" * 55)


if __name__ == "__main__":
    main()

