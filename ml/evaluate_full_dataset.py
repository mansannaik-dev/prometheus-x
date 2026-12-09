
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_DIR = PROJECT_ROOT / "data" / "bottle" / "test"
MEMORY_BANK_PATH = (
    PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
)
THRESHOLD_PATH = PROJECT_ROOT / "configs" / "bottle_threshold.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CATEGORIES = [
    "good",
    "broken_large",
    "broken_small",
    "contamination",
]

DEVICE = torch.device("cpu")


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_auc(labels, scores):
    positive_scores = [
        score for label, score in zip(labels, scores) if label == 1
    ]
    negative_scores = [
        score for label, score in zip(labels, scores) if label == 0
    ]

    if not positive_scores or not negative_scores:
        return 0.0

    wins = 0
    ties = 0

    for positive in positive_scores:
        for negative in negative_scores:
            if positive > negative:
                wins += 1
            elif positive == negative:
                ties += 1

    return (wins + 0.5 * ties) / (
        len(positive_scores) * len(negative_scores)
    )


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

@torch.no_grad()
def main():

    print("=" * 60)
    print("PROMETHEUS-X | CALIBRATED FULL DATASET EVALUATION")
    print("=" * 60)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["threshold"])

    feature_processor = FeatureProcessor().to(DEVICE)
    feature_processor.eval()

    scorer = NearestNeighborAnomalyScorer(
        str(MEMORY_BANK_PATH)
    )

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    labels = []
    scores = []
    results = []

    for category in CATEGORIES:

        category_dir = DATASET_DIR / category

        if not category_dir.exists():
            raise FileNotFoundError(
                f"Dataset category not found: {category_dir}"
            )

        image_paths = sorted(category_dir.glob("*.png"))

        print(f"\nEvaluating: {category}")
        print(f"Images: {len(image_paths)}")

        for index, image_path in enumerate(image_paths, start=1):

            image = Image.open(image_path).convert("RGB")
            input_tensor = transform(image).unsqueeze(0).to(DEVICE)

            feature_map = feature_processor(input_tensor)

            batch_size, channels, height, width = feature_map.shape

            patches = (
                feature_map
                .permute(0, 2, 3, 1)
                .reshape(-1, channels)
            )

            patch_scores = scorer.score_patches(patches)

            # Same image score definition used during calibration.
            image_score = patch_scores.max().item()

            actual_label = 0 if category == "good" else 1
            predicted_label = 1 if image_score > threshold else 0

            labels.append(actual_label)
            scores.append(image_score)

            results.append({
                "image": image_path.name,
                "category": category,
                "actual_label": actual_label,
                "image_score": image_score,
                "threshold": threshold,
                "predicted_label": predicted_label,
                "decision": (
                    "ANOMALY SUSPECTED"
                    if predicted_label == 1
                    else "NORMAL CANDIDATE"
                ),
            })

            if index % 5 == 0 or index == len(image_paths):
                print(f"Processed {index}/{len(image_paths)}")

    # Confusion matrix
    tp = sum(1 for a, p in zip(labels, [r["predicted_label"] for r in results])
             if a == 1 and p == 1)
    tn = sum(1 for a, p in zip(labels, [r["predicted_label"] for r in results])
             if a == 0 and p == 0)
    fp = sum(1 for a, p in zip(labels, [r["predicted_label"] for r in results])
             if a == 0 and p == 1)
    fn = sum(1 for a, p in zip(labels, [r["predicted_label"] for r in results])
             if a == 1 and p == 0)

    total = len(labels)

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    auc = calculate_auc(labels, scores)

    # Save detailed results
    csv_path = OUTPUT_DIR / "calibrated_full_evaluation.csv"

    import csv

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("CALIBRATED EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total test images: {total}")
    print(f"Fixed threshold: {threshold:.6f}")

    print("\nCONFUSION MATRIX")
    print(f"True Positives  (TP): {tp}")
    print(f"True Negatives  (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")

    print("\nIMAGE-LEVEL METRICS")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")

    print(f"\nDetailed results saved: {csv_path}")
    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
