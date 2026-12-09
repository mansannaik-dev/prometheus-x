
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVALUATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "uncertainty_policy_evaluation.csv"
)

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "test"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "uncertainty_cases_contact_sheet.png"
)


def main():

    print("=" * 70)
    print("PROMETHEUS-X | UNCERTAINTY CASE VISUALIZATION")
    print("=" * 70)

    if not EVALUATION_CSV.is_file():
        raise FileNotFoundError(EVALUATION_CSV)

    difficult_cases = []

    with open(
        EVALUATION_CSV,
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "image",
            "category",
            "actual_label",
            "image_score",
            "normal_reference_p_value",
            "uncertainty_decision",
        }

        if (
            reader.fieldnames is None
            or not required_columns.issubset(
                set(reader.fieldnames)
            )
        ):
            raise ValueError(
                "Evaluation CSV is missing required columns."
            )

        for row in reader:

            actual_label = int(row["actual_label"])
            decision = row["uncertainty_decision"]

            is_false_negative = (
                actual_label == 1
                and decision == "NORMAL CANDIDATE"
            )

            is_manual_review = (
                decision == "MANUAL REVIEW"
            )

            is_false_positive = (
                actual_label == 0
                and decision == "ANOMALY SUSPECTED"
            )

            if (
                is_false_negative
                or is_manual_review
                or is_false_positive
            ):
                difficult_cases.append(row)

    if not difficult_cases:
        raise RuntimeError(
            "No difficult cases found in the evaluation CSV."
        )

    print(f"\nDifficult cases found: {len(difficult_cases)}")

    # --------------------------------------------------
    # CREATE CONTACT SHEET
    # --------------------------------------------------

    columns = 2
    rows = (len(difficult_cases) + columns - 1) // columns

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(13, 5 * rows),
    )

    # Make axes iterable even if there is only one row.
    axes = axes.flatten()

    for index, case in enumerate(difficult_cases):

        image_name = case["image"]
        category = case["category"]

        image_path = (
            TEST_DIR
            / category
            / image_name
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as opened_image:
            image = opened_image.convert("RGB")

        actual_label = int(case["actual_label"])

        actual_text = (
            "DEFECTIVE"
            if actual_label == 1
            else "NORMAL"
        )

        score = float(case["image_score"])

        p_value = float(
            case["normal_reference_p_value"]
        )

        decision = case["uncertainty_decision"]

        title = (
            f"{category} / {image_name}\n"
            f"Actual: {actual_text}\n"
            f"Anomaly score: {score:.6f} | "
            f"Normal-reference p: {p_value:.6f}\n"
            f"Decision: {decision}"
        )

        axes[index].imshow(image)
        axes[index].set_title(
            title,
            fontsize=9,
            pad=10,
        )

        axes[index].axis("off")

        print(
            f"Loaded: {category}/{image_name} | "
            f"Actual: {actual_text} | "
            f"Decision: {decision}"
        )

    # Hide unused panels.
    for index in range(len(difficult_cases), len(axes)):
        axes[index].axis("off")

    figure.suptitle(
        "PROMETHEUS-X — Uncertainty Difficult Cases",
        fontsize=16,
        fontweight="bold",
    )

    figure.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        OUTPUT_PATH,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETED")
    print("=" * 70)

    print(f"Cases visualized: {len(difficult_cases)}")
    print(f"Contact sheet saved: {OUTPUT_PATH}")

    print("=" * 70)


if __name__ == "__main__":
    main()
