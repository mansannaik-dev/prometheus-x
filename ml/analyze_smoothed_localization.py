
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "localization_smoothed_results.csv"
)

CATEGORIES = [
    "broken_large",
    "broken_small",
    "contamination",
    "good",
]


def calculate_metrics(rows):

    tp = sum(int(row["true_positive_pixels"]) for row in rows)
    fp = sum(int(row["false_positive_pixels"]) for row in rows)
    fn = sum(int(row["false_negative_pixels"]) for row in rows)

    tn = 0

    # TN is calculated from total image pixels.
    total_pixels = len(rows) * 224 * 224
    tn = total_pixels - tp - fp - fn

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) else 0.0
    )

    accuracy = (
        (tp + tn) / total_pixels
        if total_pixels else 0.0
    )

    return {
        "images": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
    }


def main():

    print("=" * 65)
    print("PROMETHEUS-X | SMOOTHED LOCALIZATION CATEGORY ANALYSIS")
    print("=" * 65)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    with open(
        INPUT_CSV,
        "r",
        encoding="utf-8",
        newline="",
    ) as file:

        all_rows = list(csv.DictReader(file))

    print(f"Total records loaded: {len(all_rows)}")

    print("\nCATEGORY-WISE RESULTS")
    print("-" * 65)

    for category in CATEGORIES:

        category_rows = [
            row for row in all_rows
            if row["category"] == category
        ]

        if not category_rows:
            print(f"\nCategory: {category}")
            print("No records found.")
            continue

        metrics = calculate_metrics(category_rows)

        print(f"\nCategory: {category}")
        print(f"Images: {metrics['images']}")
        print(f"Pixel Precision: {metrics['precision']:.4f}")
        print(f"Pixel Recall:    {metrics['recall']:.4f}")
        print(f"Pixel F1-score:  {metrics['f1']:.4f}")
        print(f"Pixel IoU:       {metrics['iou']:.4f}")
        print(f"Pixel Accuracy:  {metrics['accuracy']:.4f}")

    print("\n" + "=" * 65)
    print("CATEGORY ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
