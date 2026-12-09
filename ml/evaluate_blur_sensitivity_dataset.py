
import csv
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageFilter

from ml.image_quality import ImageQualityValidator


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "test"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR
    / "blur_sensitivity_dataset_results.csv"
)

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}

BLUR_RADII = [
    0.5,
    1.0,
    1.5,
]


def main():

    print("=" * 70)
    print("PROMETHEUS-X | DATASET-WIDE BLUR SENSITIVITY")
    print("=" * 70)

    if not TEST_DIR.is_dir():
        raise FileNotFoundError(
            f"Test dataset directory not found: {TEST_DIR}"
        )

    image_paths = sorted(
        path
        for path in TEST_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError("No test images found.")

    validator = ImageQualityValidator()

    # Include original images as the baseline.
    conditions = [
        ("original", None),
    ]

    conditions.extend(
        (f"blur_{radius}", radius)
        for radius in BLUR_RADII
    )

    records = []

    summary = defaultdict(
        lambda: {
            "total": 0,
            "flagged": 0,
            "blur_scores": [],
        }
    )

    category_summary = defaultdict(
        lambda: {
            "total": 0,
            "flagged": 0,
        }
    )

    print(f"\nDataset images: {len(image_paths)}")
    print(f"Blur threshold: 15.0")
    print(f"Blur conditions: {len(conditions)}")
    print(
        f"Total image evaluations: "
        f"{len(image_paths) * len(conditions)}"
    )

    print("\nEvaluating images...")

    # Temporary images are deleted automatically when
    # the TemporaryDirectory context ends.
    with tempfile.TemporaryDirectory(
        prefix="prometheus_blur_test_"
    ) as temporary_directory:

        temporary_directory = Path(
            temporary_directory
        )

        for image_index, image_path in enumerate(
            image_paths,
            start=1,
        ):

            category = image_path.parent.name

            with Image.open(image_path) as opened_image:
                original = opened_image.convert("RGB")

            for condition_name, blur_radius in conditions:

                if blur_radius is None:
                    test_image = original
                else:
                    test_image = original.filter(
                        ImageFilter.GaussianBlur(
                            radius=blur_radius
                        )
                    )

                temporary_image_path = (
                    temporary_directory
                    / f"image_{image_index}_{condition_name}.png"
                )

                test_image.save(
                    temporary_image_path,
                    format="PNG",
                )

                result = validator.validate_path(
                    temporary_image_path
                )

                blur_score = result["metrics"].get(
                    "blur_score",
                    "",
                )

                blur_detected = (
                    "POSSIBLY_BLURRY"
                    in result["issues"]
                )

                record = {
                    "image": image_path.name,
                    "category": category,
                    "condition": condition_name,
                    "blur_radius": (
                        ""
                        if blur_radius is None
                        else blur_radius
                    ),
                    "blur_score": blur_score,
                    "blur_detected": blur_detected,
                    "status": result["status"],
                    "issues": ";".join(result["issues"]),
                }

                records.append(record)

                key = (condition_name, category)

                summary[key]["total"] += 1
                summary[key]["blur_scores"].append(
                    blur_score
                )

                if blur_detected:
                    summary[key]["flagged"] += 1

                category_key = (
                    condition_name,
                    category,
                )

                category_summary[category_key]["total"] += 1

                if blur_detected:
                    category_summary[category_key]["flagged"] += 1

            if (
                image_index % 10 == 0
                or image_index == len(image_paths)
            ):
                print(
                    f"Processed {image_index}/"
                    f"{len(image_paths)} source images"
                )

    # --------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "image",
        "category",
        "condition",
        "blur_radius",
        "blur_score",
        "blur_detected",
        "status",
        "issues",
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

    print("\n" + "=" * 70)
    print("OVERALL BLUR SENSITIVITY RESULTS")
    print("=" * 70)

    print(
        f"{'Condition':<18}"
        f"{'Total':>8}"
        f"{'Flagged':>10}"
        f"{'Flag rate':>12}"
        f"{'Mean score':>14}"
    )

    print("-" * 62)

    for condition_name, _ in conditions:

        total = 0
        flagged = 0
        all_scores = []

        for category in sorted(
            {path.parent.name for path in image_paths}
        ):

            result = summary[
                (condition_name, category)
            ]

            total += result["total"]
            flagged += result["flagged"]
            all_scores.extend(
                result["blur_scores"]
            )

        flag_rate = (
            flagged / total * 100
            if total else 0.0
        )

        mean_score = (
            sum(all_scores) / len(all_scores)
            if all_scores else 0.0
        )

        print(
            f"{condition_name:<18}"
            f"{total:>8}"
            f"{flagged:>10}"
            f"{flag_rate:>11.2f}%"
            f"{mean_score:>14.4f}"
        )

    # --------------------------------------------------
    # CATEGORY-WISE FLAG COUNTS
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("CATEGORY-WISE BLUR DETECTION")
    print("=" * 70)

    print(
        f"{'Condition':<18}"
        f"{'Category':<20}"
        f"{'Total':>8}"
        f"{'Flagged':>10}"
    )

    print("-" * 56)

    for condition_name, _ in conditions:

        for category in sorted(
            {path.parent.name for path in image_paths}
        ):

            result = category_summary[
                (condition_name, category)
            ]

            print(
                f"{condition_name:<18}"
                f"{category:<20}"
                f"{result['total']:>8}"
                f"{result['flagged']:>10}"
            )

    print("\nCSV saved:")
    print(OUTPUT_CSV)

    print("\nDataset-wide blur sensitivity evaluation completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
