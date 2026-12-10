
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
DISPLAY_SIZE = 448
OVERLAY_ALPHA = 0.45

TRAIN_GOOD_DIR = (
    PROJECT_ROOT / "data" / "bottle" / "train" / "good"
)

SPLIT_PATH = (
    PROJECT_ROOT
    / "configs"
    / "bottle_calibration_split.json"
)

MEMORY_BANK_PATH = (
    PROJECT_ROOT
    / "models"
    / "bottle_memory_bank_calibrated.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

SELECTED_IMAGES = [
    "002.png",
    "064.png",
    "160.png",
]


# --------------------------------------------------
# TRANSFORM
# --------------------------------------------------

def load_transform():

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

@torch.no_grad()
def extract_patch_features(
    image_path,
    processor,
    transform,
):

    with Image.open(image_path) as opened_image:
        image = opened_image.convert("RGB")

    input_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    feature_map = processor(input_tensor)

    _, channels, height, width = feature_map.shape

    patches = (
        feature_map
        .permute(0, 2, 3, 1)
        .reshape(-1, channels)
    )

    return patches, (height, width)


# --------------------------------------------------
# HEATMAP
# --------------------------------------------------

def create_heatmap(distance_map):

    lower = float(np.percentile(distance_map, 1))
    upper = float(np.percentile(distance_map, 99))

    if upper <= lower:
        upper = lower + 1e-8

    normalized = np.clip(
        (distance_map - lower) / (upper - lower),
        0.0,
        1.0,
    )

    red = np.clip(2.0 * normalized, 0.0, 1.0)
    green = np.clip(2.0 * normalized - 0.5, 0.0, 1.0)
    blue = np.clip(1.0 - 1.5 * normalized, 0.0, 1.0)

    heatmap = np.stack(
        [red, green, blue],
        axis=-1,
    )

    return Image.fromarray(
        (heatmap * 255).astype(np.uint8),
        mode="RGB",
    )


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def create_visualization(image_path, distance_map):

    with Image.open(image_path) as opened_image:
        original = opened_image.convert("RGB")

    original = original.resize(
        (DISPLAY_SIZE, DISPLAY_SIZE),
        Image.Resampling.BICUBIC,
    )

    heatmap = create_heatmap(distance_map)

    heatmap = heatmap.resize(
        (DISPLAY_SIZE, DISPLAY_SIZE),
        Image.Resampling.BICUBIC,
    )

    overlay = Image.blend(
        original,
        heatmap,
        OVERLAY_ALPHA,
    )

    header_height = 45

    canvas = Image.new(
        "RGB",
        (DISPLAY_SIZE * 2, DISPLAY_SIZE + header_height),
        "white",
    )

    canvas.paste(original, (0, header_height))
    canvas.paste(overlay, (DISPLAY_SIZE, header_height))

    draw = ImageDraw.Draw(canvas)

    draw.text((15, 15), "NORMAL CALIBRATION IMAGE", fill="black")
    draw.text(
        (DISPLAY_SIZE + 15, 15),
        "PATCH DISTANCE OVERLAY",
        fill="black",
    )

    return canvas


# --------------------------------------------------
# MAIN
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 70)
    print("PROMETHEUS-X | NORMAL CALIBRATION REGION VISUALIZATION")
    print("=" * 70)

    for path in [
        TRAIN_GOOD_DIR,
        SPLIT_PATH,
        MEMORY_BANK_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}"
            )

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    calibration_images = set(
        split_data["calibration_images"]
    )

    for filename in SELECTED_IMAGES:
        if filename not in calibration_images:
            raise ValueError(
                f"{filename} is not in the calibration split."
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading feature processor...")

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    transform = load_transform()

    print("\nLoading calibrated memory bank...")

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    print("\nProcessing normal calibration images...\n")

    for filename in SELECTED_IMAGES:

        image_path = TRAIN_GOOD_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(
                f"Calibration image not found: {image_path}"
            )

        print("-" * 65)
        print(f"Image: {filename}")

        patches, feature_shape = extract_patch_features(
            image_path,
            processor,
            transform,
        )

        height, width = feature_shape

        if patches.shape[1] != scorer.feature_dimension:
            raise ValueError(
                f"Feature dimension mismatch for {filename}."
            )

        patch_distances = scorer.score_patches(patches)

        distances = (
            patch_distances
            .detach()
            .cpu()
            .numpy()
        )

        if len(distances) != height * width:
            raise ValueError(
                f"Patch count mismatch for {filename}."
            )

        distance_map = distances.reshape(height, width)

        visualization = create_visualization(
            image_path,
            distance_map,
        )

        output_path = (
            OUTPUT_DIR
            / f"calibration_shift_regions_{image_path.stem}.png"
        )

        visualization.save(output_path)

        print(f"Feature grid: {height} x {width}")
        print(f"Patch count: {len(distances)}")
        print(f"Mean patch distance: {distances.mean():.8f}")
        print(f"Maximum patch distance: {distances.max():.8f}")
        print(f"Saved: {output_path}")

    print("\n" + "=" * 70)
    print("CALIBRATION VISUALIZATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
