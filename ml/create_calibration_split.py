
from pathlib import Path
import json
import random

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = (
    PROJECT_ROOT / "data" / "bottle" / "train" / "good"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "configs"
    / "bottle_calibration_split.json"
)

CALIBRATION_RATIO = 0.20
RANDOM_SEED = 42


def main():

    print("=" * 55)
    print("PROMETHEUS-X | CALIBRATION DATASET SPLIT")
    print("=" * 55)

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"Training directory not found: {TRAIN_DIR}"
        )

    image_paths = sorted(
        list(TRAIN_DIR.glob("*.png"))
        + list(TRAIN_DIR.glob("*.jpg"))
        + list(TRAIN_DIR.glob("*.jpeg"))
    )

    if len(image_paths) < 2:
        raise RuntimeError(
            "Not enough normal images to create a split."
        )

    image_names = [path.name for path in image_paths]

    # Reproducible random split
    random_generator = random.Random(RANDOM_SEED)
    random_generator.shuffle(image_names)

    calibration_count = round(
        len(image_names) * CALIBRATION_RATIO
    )

    calibration_images = sorted(
        image_names[:calibration_count]
    )

    memory_bank_images = sorted(
        image_names[calibration_count:]
    )

    # Verify no overlap
    overlap = set(memory_bank_images) & set(calibration_images)

    if overlap:
        raise RuntimeError(
            "Data leakage detected: image overlap found."
        )

    split_data = {
        "dataset": "MVTec AD Bottle",
        "random_seed": RANDOM_SEED,
        "calibration_ratio": CALIBRATION_RATIO,
        "total_images": len(image_names),
        "memory_bank_count": len(memory_bank_images),
        "calibration_count": len(calibration_images),
        "memory_bank_images": memory_bank_images,
        "calibration_images": calibration_images,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            split_data,
            file,
            indent=4
        )

    print("Total normal images:", len(image_names))
    print("Memory bank images:", len(memory_bank_images))
    print("Calibration images:", len(calibration_images))
    print("Overlapping images:", len(overlap))
    print("Random seed:", RANDOM_SEED)

    print("\nSplit file saved:", OUTPUT_PATH)

    print("\nCalibration split created successfully.")
    print("=" * 55)


if __name__ == "__main__":
    main()
