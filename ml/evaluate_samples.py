
from pathlib import Path
import sys
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly_detector import AnomalyDetector


TEST_DIR = PROJECT_ROOT / "data" / "bottle" / "test"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SAMPLES_PER_CATEGORY = 5

CATEGORIES = [
    "good",
    "broken_large",
    "broken_small",
    "contamination",
]


def get_images(category):

    folder = TEST_DIR / category

    if not folder.exists():
        raise FileNotFoundError(
            f"Category folder not found: {folder}"
        )

    images = sorted(
        list(folder.glob("*.png"))
        + list(folder.glob("*.jpg"))
        + list(folder.glob("*.jpeg"))
    )

    if not images:
        raise RuntimeError(
            f"No images found in {folder}"
        )

    return images[:SAMPLES_PER_CATEGORY]


def main():

    print("=" * 60)
    print("PROMETHEUS-X | MULTI-IMAGE EVALUATION")
    print("=" * 60)

    detector = AnomalyDetector()

    results = []

    for category in CATEGORIES:

        images = get_images(category)

        print(f"\nEvaluating category: {category}")

        category_scores = []

        for index, image_path in enumerate(images, start=1):

            _, anomaly_map, image_score = detector.predict(
                image_path
            )

            category_scores.append(image_score)

            results.append({
                "category": category,
                "image": image_path.name,
                "anomaly_score": round(image_score, 6),
                "mean_patch_score": round(
                    anomaly_map.mean().item(), 6
                ),
            })

            print(
                f"{index}/{len(images)} | "
                f"{image_path.name} | "
                f"Score: {image_score:.6f}"
            )

        average_score = sum(category_scores) / len(category_scores)

        print(
            f"Average {category} score: "
            f"{average_score:.6f}"
        )

    # Save CSV results
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = OUTPUT_DIR / "evaluation_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "category",
                "image",
                "anomaly_score",
                "mean_patch_score",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    for category in CATEGORIES:

        scores = [
            row["anomaly_score"]
            for row in results
            if row["category"] == category
        ]

        average = sum(scores) / len(scores)

        print(
            f"{category}: "
            f"Average anomaly score = {average:.6f}"
        )

    print("\nTotal images evaluated:", len(results))
    print("CSV saved:", csv_path)

    print("\nEvaluation completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
