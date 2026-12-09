
import csv
from pathlib import Path
from collections import defaultdict


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "localization_morphological_closing.csv"
)


def calculate_metrics(tp, tn, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn
        else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
        if tp + tn + fp + fn
        else 0.0
    )

    return precision, recall, f1, iou, accuracy


def main():

    print("=" * 65)
    print("PROMETHEUS-X | MORPHOLOGICAL CLOSING CATEGORY ANALYSIS")
    print("=" * 65)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    category_totals = defaultdict(
        lambda: {
            "TP": 0,
            "TN": 0,
            "FP": 0,
            "FN": 0,
            "images": 0,
        }
    )

    with open(
        INPUT_PATH,
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            category = row["category"]

            category_totals[category]["TP"] += int(row["TP"])
            category_totals[category]["TN"] += int(row["TN"])
            category_totals[category]["FP"] += int(row["FP"])
            category_totals[category]["FN"] += int(row["FN"])
            category_totals[category]["images"] += 1

    print("\nCATEGORY-WISE RESULTS")
    print("-" * 65)

    for category in [
        "broken_large",
        "broken_small",
        "contamination",
        "good",
    ]:

        values = category_totals[category]

        tp = values["TP"]
        tn = values["TN"]
        fp = values["FP"]
        fn = values["FN"]

        precision, recall, f1, iou, accuracy = (
            calculate_metrics(tp, tn, fp, fn)
        )

        print(f"\nCategory: {category}")
        print(f"Images: {values['images']}")
        print(f"Pixel Precision: {precision:.4f}")
        print(f"Pixel Recall:    {recall:.4f}")
        print(f"Pixel F1-score:  {f1:.4f}")
        print(f"Pixel IoU:       {iou:.4f}")
        print(f"Pixel Accuracy:  {accuracy:.4f}")

    print("\n" + "=" * 65)
    print("MORPHOLOGICAL CLOSING CATEGORY ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
