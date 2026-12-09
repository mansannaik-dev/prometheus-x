
import csv
from collections import Counter, defaultdict
from pathlib import Path

from ml.image_quality import ImageQualityValidator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_ROOT / "data" / "bottle" / "test"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = OUTPUT_DIR / "image_quality_evaluation.csv"

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}


def main():

    print("=" * 65)
    print("PROMETHEUS-X | FULL IMAGE QUALITY EVALUATION")
    print("=" * 65)

    if not TEST_DIR.is_dir():
        raise FileNotFoundError(
            f"Test dataset directory not found: {TEST_DIR}"
        )

    validator = ImageQualityValidator()

    records = []
    category_results = defaultdict(list)
    issue_counter = Counter()

    image_paths = sorted(
        path
        for path in TEST_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError(
            f"No test images found in: {TEST_DIR}"
        )

    print(f"\nTest images found: {len(image_paths)}")
    print("\nEvaluating image quality...\n")

    for index, image_path in enumerate(image_paths, start=1):

        category = image_path.parent.name

        result = validator.validate_path(image_path)

        metrics = result["metrics"]
        issues = result["issues"]

        record = {
            "image": image_path.name,
            "category": category,
            "status": result["status"],
            "is_acceptable": result["is_acceptable"],
            "issues": ";".join(issues),
            "width": metrics.get("width", ""),
            "height": metrics.get("height", ""),
            "blur_score": metrics.get("blur_score", ""),
            "brightness_mean": metrics.get(
                "brightness_mean", ""
            ),
        }

        records.append(record)
        category_results[category].append(result)

        for issue in issues:
            issue_counter[issue] += 1

        if index % 10 == 0 or index == len(image_paths):
            print(
                f"Processed {index}/{len(image_paths)} images"
            )

    # --------------------------------------------------
    # SAVE CSV RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "image",
        "category",
        "status",
        "is_acceptable",
        "issues",
        "width",
        "height",
        "blur_score",
        "brightness_mean",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------------------
    # OVERALL SUMMARY
    # --------------------------------------------------

    acceptable_count = sum(
        result["is_acceptable"]
        for result in (
            result
            for results in category_results.values()
            for result in results
        )
    )

    manual_review_count = len(records) - acceptable_count

    print("\n" + "=" * 65)
    print("OVERALL QUALITY SUMMARY")
    print("=" * 65)

    print(f"Total images: {len(records)}")
    print(f"Ready for inspection: {acceptable_count}")
    print(f"Manual review: {manual_review_count}")

    ready_percentage = (
        acceptable_count / len(records)
    ) * 100

    review_percentage = (
        manual_review_count / len(records)
    ) * 100

    print(f"Ready percentage: {ready_percentage:.2f}%")
    print(f"Manual review percentage: {review_percentage:.2f}%")

    # --------------------------------------------------
    # CATEGORY-WISE SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CATEGORY-WISE QUALITY SUMMARY")
    print("=" * 65)

    print(
        f"{'Category':<20}"
        f"{'Total':>8}"
        f"{'Ready':>10}"
        f"{'Review':>10}"
    )

    print("-" * 48)

    for category in sorted(category_results):

        results = category_results[category]

        total = len(results)

        ready = sum(
            result["is_acceptable"]
            for result in results
        )

        review = total - ready

        print(
            f"{category:<20}"
            f"{total:>8}"
            f"{ready:>10}"
            f"{review:>10}"
        )

    # --------------------------------------------------
    # ISSUE SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("QUALITY ISSUE SUMMARY")
    print("=" * 65)

    if issue_counter:

        for issue, count in sorted(
            issue_counter.items()
        ):
            print(f"{issue}: {count}")

    else:
        print("No quality issues detected.")

    print("\nCSV saved:")
    print(OUTPUT_CSV)

    print("\nFull image quality evaluation completed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
