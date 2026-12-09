
from pathlib import Path
import json
import csv
import sys

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


SPLIT_PATH = PROJECT_ROOT / "configs" / "bottle_calibration_split.json"

MEMORY_BANK_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)

TRAIN_DIR = PROJECT_ROOT / "data" / "bottle" / "train" / "good"

OUTPUT_CSV = PROJECT_ROOT / "outputs" / "calibration_scores.csv"
OUTPUT_JSON = PROJECT_ROOT / "configs" / "bottle_threshold.json"

IMAGE_SIZE = 224
DEVICE = torch.device("cpu")


def main():

    print("=" * 60)
    print("PROMETHEUS-X | NORMAL THRESHOLD CALIBRATION")
    print("=" * 60)

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(SPLIT_PATH)

    if not MEMORY_BANK_PATH.exists():
        raise FileNotFoundError(MEMORY_BANK_PATH)

    with open(SPLIT_PATH, "r", encoding="utf-8") as file:
        split_data = json.load(file)

    calibration_images = split_data["calibration_images"]

    print("Calibration images:", len(calibration_images))

    checkpoint = torch.load(
        MEMORY_BANK_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    print("Memory bank shape:", checkpoint["memory_bank"].shape)

    processor = FeatureProcessor().to(DEVICE)
    processor.eval()

    # The scorer expects the memory bank file path.
    scorer = NearestNeighborAnomalyScorer(MEMORY_BANK_PATH)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    results = []

    print("\nScoring normal calibration images...")

    with torch.no_grad():

        for index, image_name in enumerate(calibration_images, start=1):

            image_path = TRAIN_DIR / image_name

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            image = Image.open(image_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(DEVICE)

            feature_maps = processor(image_tensor)

            patches = (
                feature_maps
                .permute(0, 2, 3, 1)
                .reshape(-1, feature_maps.shape[1])
            )

            patch_scores = scorer.score_patches(patches)

            image_score = patch_scores.max().item()

            results.append({
                "image": image_name,
                "anomaly_score": image_score
            })

            if index % 5 == 0 or index == len(calibration_images):
                print(
                    f"Processed {index}/{len(calibration_images)} images"
                )

    scores = [
        item["anomaly_score"]
        for item in results
    ]

    scores_tensor = torch.tensor(scores, dtype=torch.float32)

    threshold = torch.quantile(
        scores_tensor,
        0.95
    ).item()

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["image", "anomaly_score"]
        )

        writer.writeheader()
        writer.writerows(results)

    threshold_data = {
        "dataset": "MVTec AD Bottle",
        "method": "95th percentile of normal calibration image scores",
        "percentile": 95,
        "threshold": threshold,
        "calibration_image_count": len(scores),
        "memory_bank_image_count": checkpoint["num_training_images"],
        "memory_bank_path": "models/bottle_memory_bank_calibrated.pt",
        "score_type": "maximum patch cosine distance",
        "random_seed": split_data["random_seed"]
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_data,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("CALIBRATION SUMMARY")
    print("=" * 60)

    print("Calibration images:", len(scores))
    print("Minimum normal score:", round(min(scores), 6))
    print("Maximum normal score:", round(max(scores), 6))
    print(
        "Average normal score:",
        round(sum(scores) / len(scores), 6)
    )
    print("95th percentile threshold:", round(threshold, 6))

    print("\nCSV saved:", OUTPUT_CSV)
    print("Threshold configuration saved:", OUTPUT_JSON)

    print("\nThreshold calibration completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
