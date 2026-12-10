import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat, ImageFilter


ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "data" / "bottle" / "test" / "good"
TRAIN_DIR = ROOT / "data" / "bottle" / "train" / "good"
SPLIT_FILE = ROOT / "configs" / "bottle_calibration_split.json"

FLAGGED_IMAGES = ["007.png", "015.png", "019.png"]


def calculate_metrics(image_path):
    with Image.open(image_path) as source:
        grayscale = source.convert("L")

    brightness = ImageStat.Stat(grayscale).mean[0]
    contrast = ImageStat.Stat(grayscale).stddev[0]
    edges = grayscale.filter(ImageFilter.FIND_EDGES)
    sharpness = ImageStat.Stat(edges).mean[0]

    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
    }


def main():
    with open(SPLIT_FILE, "r", encoding="utf-8") as file:
        split = json.load(file)

    calibration_images = split["calibration_images"]

    groups = {
        "FLAGGED TEST IMAGES": [
            TEST_DIR / name for name in FLAGGED_IMAGES
        ],
        "NORMAL CALIBRATION IMAGES": [
            TRAIN_DIR / name for name in calibration_images
        ],
    }

    results = {}

    print("=" * 85)
    print("PROMETHEUS-X | FLAGGED IMAGE QUALITY ANALYSIS")
    print("=" * 85)

    print(
        "{:<29}{:<15}{:>12}{:>12}{:>12}".format(
            "GROUP", "IMAGE", "BRIGHTNESS", "CONTRAST", "SHARPNESS"
        )
    )
    print("-" * 85)

    for group, paths in groups.items():
        group_results = []

        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {path}"
                )

            metrics = calculate_metrics(path)
            group_results.append(metrics)

            print(
                "{:<29}{:<15}{:>12.2f}{:>12.2f}{:>12.2f}".format(
                    group,
                    path.name,
                    metrics["brightness"],
                    metrics["contrast"],
                    metrics["sharpness"],
                )
            )

        results[group] = group_results

    print("\n" + "=" * 85)
    print("GROUP-WISE METRIC SUMMARY")
    print("=" * 85)

    for group, rows in results.items():
        print("\n" + group)

        for metric in ["brightness", "contrast", "sharpness"]:
            values = np.array(
                [row[metric] for row in rows],
                dtype=np.float64,
            )

            print(
                "{}: mean={:.3f}, min={:.3f}, max={:.3f}".format(
                    metric,
                    np.mean(values),
                    np.min(values),
                    np.max(values),
                )
            )

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
