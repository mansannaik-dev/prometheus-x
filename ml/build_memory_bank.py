
from pathlib import Path
import json
import random

import torch
from PIL import Image
from torchvision import transforms

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.feature_processing import FeatureProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_PATH = PROJECT_ROOT / "configs" / "bottle_calibration_split.json"

TRAIN_DIR = PROJECT_ROOT / "data" / "bottle" / "train" / "good"

OUTPUT_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)

IMAGE_SIZE = 224
PATCHES_PER_IMAGE = 48
BATCH_SIZE = 4
RANDOM_SEED = 42

DEVICE = torch.device("cpu")


def main():

    print("=" * 60)
    print("PROMETHEUS-X | CALIBRATED MEMORY BANK BUILDER")
    print("=" * 60)

    # Load calibration split
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Calibration split not found: {SPLIT_PATH}"
        )

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    image_names = split_data["memory_bank_images"]

    if len(image_names) != split_data["memory_bank_count"]:
        raise ValueError("Memory bank image count mismatch.")

    # Verify image files
    image_paths = [TRAIN_DIR / name for name in image_names]

    missing_images = [
        path for path in image_paths if not path.exists()
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} memory bank images are missing."
        )

    print("Memory bank images:", len(image_paths))
    print("Calibration images kept separate:",
          len(split_data["calibration_images"]))

    # Reproducible patch sampling
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    # Load feature processor
    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    memory_bank_features = []

    print("\nExtracting normal image features...")

    with torch.no_grad():

        for start in range(0, len(image_paths), BATCH_SIZE):

            batch_paths = image_paths[
                start:start + BATCH_SIZE
            ]

            batch_images = []

            for image_path in batch_paths:
                image = Image.open(image_path).convert("RGB")
                image_tensor = transform(image)
                batch_images.append(image_tensor)

            image_batch = torch.stack(batch_images).to(DEVICE)

            # Extract combined feature maps
            feature_maps = processor(image_batch)

            # Convert feature maps into patch vectors
            batch_size = feature_maps.shape[0]

            patches = (
                feature_maps
                .permute(0, 2, 3, 1)
                .reshape(batch_size, -1, feature_maps.shape[1])
            )

            # Select 48 patches from each image
            for image_patches in patches:

                indices = torch.randperm(
                    image_patches.shape[0]
                )[:PATCHES_PER_IMAGE]

                selected_patches = image_patches[indices]

                memory_bank_features.append(
                    selected_patches.cpu()
                )

            completed = min(
                start + len(batch_paths),
                len(image_paths)
            )

            print(
                f"Processed {completed}/{len(image_paths)} images"
            )

    # Combine all selected patches
    memory_bank = torch.cat(
        memory_bank_features,
        dim=0
    )

    # Save separately from original memory bank
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "memory_bank": memory_bank,
            "num_training_images": len(image_paths),
            "patches_per_image": PATCHES_PER_IMAGE,
            "feature_dimension": memory_bank.shape[1],
            "image_size": IMAGE_SIZE,
            "random_seed": RANDOM_SEED,
            "calibration_images_excluded": len(
                split_data["calibration_images"]
            )
        },
        OUTPUT_PATH
    )

    print("\n" + "=" * 60)
    print("CALIBRATED MEMORY BANK SUMMARY")
    print("=" * 60)

    print("Memory bank shape:", memory_bank.shape)
    print("Training images:", len(image_paths))
    print("Patches per image:", PATCHES_PER_IMAGE)
    print("Total patches:", memory_bank.shape[0])
    print("Feature dimension:", memory_bank.shape[1])

    print("\nSaved:", OUTPUT_PATH)
    print("\nCalibrated memory bank created successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
