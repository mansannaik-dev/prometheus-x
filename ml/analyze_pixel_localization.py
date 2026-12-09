
import csv
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "localization_pixel_threshold_results.csv"
)

IMAGE_SIZE = 224
TOTAL_PIXELS = IMAGE_SIZE * IMAGE_SIZE


def calculate_metrics(tp, fp, fn, tn):

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + fp + fn + tn)
        if tp + fp + fn + tn else 0.0
    )

    return precision, recall, f1, iou, accuracy


def main():

    print("=" * 65)
    print("PROMETHEUS-X | PIXEL THRESHOLD CATEGORY ANALYSIS")
    print("=" * 65)

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Pixel localization results not found: {CSV_PATH}"
        )

    categories = defaultdict(
        lambda: {
            "images": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "iou_sum": 0.0,
        }
    )

    with open(CSV_PATH, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            category = row["category"]
            item = categories[category]

            image_tp = int(row["true_positive_pixels"])
            image_fp = int(row["false_positive_pixels"])
            image_fn = int(row["false_negative_pixels"])

            image_tn = (
                TOTAL_PIXELS
                - image_tp
                - image_fp
                - image_fn
            )

            if image_tn < 0:
                raise ValueError(
                    f"Invalid pixel counts for {row['image']}"
                )

            item["images"] += 1
            item["tp"] += image_tp
            item["fp"] += image_fp
            item["fn"] += image_fn
            item["tn"] += image_tn
            item["iou_sum"] += float(row["iou"])

    print("\nCATEGORY-WISE RESULTS")
    print("-" * 65)

    for category in sorted(categories):

        item = categories[category]

        precision, recall, f1, iou, accuracy = calculate_metrics(
            item["tp"],
            item["fp"],
            item["fn"],
            item["tn"],
        )

        mean_image_iou = (
            item["iou_sum"] / item["images"]
        )

        print(f"\nCategory: {category}")
        print(f"Images: {item['images']}")
        print(f"Pixel Precision: {precision:.4f}")
        print(f"Pixel Recall:    {recall:.4f}")
        print(f"Pixel F1-score:  {f1:.4f}")
        print(f"Pixel IoU:       {iou:.4f}")
        print(f"Pixel Accuracy:  {accuracy:.4f}")
        print(f"Mean image IoU:  {mean_image_iou:.4f}")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
