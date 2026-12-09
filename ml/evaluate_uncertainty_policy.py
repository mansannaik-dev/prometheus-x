
import csv
from collections import Counter, defaultdict
from pathlib import Path

from ml.uncertainty import NormalReferenceUncertainty


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "calibrated_full_evaluation.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "uncertainty_policy_evaluation.csv"
)

CALIBRATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "calibration_scores.csv"
)


def safe_percentage(numerator, denominator):
    if denominator == 0:
        return 0.0

    return numerator / denominator * 100.0


def main():

    print("=" * 70)
    print("PROMETHEUS-X | UNCERTAINTY POLICY EVALUATION")
    print("=" * 70)

    # --------------------------------------------------
    # CHECK INPUT FILES
    # --------------------------------------------------

    for path in [INPUT_CSV, CALIBRATION_CSV]:

        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # --------------------------------------------------
    # LOAD UNCERTAINTY EVALUATOR
    # --------------------------------------------------

    uncertainty = NormalReferenceUncertainty.from_csv(
        CALIBRATION_CSV,
        anomaly_p_threshold=0.05,
        review_p_threshold=0.10,
    )

    print(
        f"\nNormal calibration samples: "
        f"{uncertainty.calibration_count}"
    )

    print(
        f"Anomaly p-value threshold: "
        f"{uncertainty.anomaly_p_threshold}"
    )

    print(
        f"Manual-review p-value threshold: "
        f"{uncertainty.review_p_threshold}"
    )

    # --------------------------------------------------
    # LOAD EXISTING TEST RESULTS
    # --------------------------------------------------

    records = []

    with open(
        INPUT_CSV,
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
            "predicted_label",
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

        for row_number, row in enumerate(
            reader,
            start=2,
        ):

            try:
                actual_label = int(row["actual_label"])
                image_score = float(row["image_score"])
                original_prediction = int(
                    row["predicted_label"]
                )

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid evaluation data at CSV row {row_number}."
                ) from error

            if actual_label not in (0, 1):
                raise ValueError(
                    f"Invalid actual label at CSV row {row_number}."
                )

            if original_prediction not in (0, 1):
                raise ValueError(
                    f"Invalid predicted label at CSV row {row_number}."
                )

            # --------------------------------------------------
            # APPLY UNCERTAINTY EVALUATION
            # --------------------------------------------------

            result = uncertainty.evaluate(image_score)

            evaluated_record = {
                **row,
                "normal_reference_p_value": (
                    result["normal_reference_p_value"]
                ),
                "calibration_exceedances": (
                    result[
                        "calibration_scores_greater_or_equal"
                    ]
                ),
                "uncertainty_decision": result["decision"],
            }

            records.append(evaluated_record)

    if not records:
        raise RuntimeError(
            "No evaluation records were found."
        )

    # --------------------------------------------------
    # SAVE PER-IMAGE RESULTS
    # --------------------------------------------------

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_fields = list(records[0].keys())

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=output_fields,
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------------------
    # DECISION COUNTS
    # --------------------------------------------------

    decision_counts = Counter(
        row["uncertainty_decision"]
        for row in records
    )

    total = len(records)

    anomaly_suspected = decision_counts[
        "ANOMALY SUSPECTED"
    ]

    manual_review = decision_counts[
        "MANUAL REVIEW"
    ]

    normal_candidate = decision_counts[
        "NORMAL CANDIDATE"
    ]

    # --------------------------------------------------
    # AUTOMATIC DECISION CONFUSION COUNTS
    # --------------------------------------------------

    # MANUAL REVIEW records are deliberately excluded
    # from automatic classification metrics.

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    review_defective = 0
    review_normal = 0

    for row in records:

        actual = int(row["actual_label"])
        decision = row["uncertainty_decision"]

        if decision == "ANOMALY SUSPECTED":

            if actual == 1:
                tp += 1
            else:
                fp += 1

        elif decision == "NORMAL CANDIDATE":

            if actual == 0:
                tn += 1
            else:
                fn += 1

        elif decision == "MANUAL REVIEW":

            if actual == 1:
                review_defective += 1
            else:
                review_normal += 1

    automatically_decided = tp + fp + tn + fn

    coverage = safe_percentage(
        automatically_decided,
        total,
    )

    selective_accuracy = safe_percentage(
        tp + tn,
        automatically_decided,
    )

    # --------------------------------------------------
    # ORIGINAL MODEL BASELINE
    # --------------------------------------------------

    baseline_tp = 0
    baseline_fp = 0
    baseline_tn = 0
    baseline_fn = 0

    for row in records:

        actual = int(row["actual_label"])
        predicted = int(row["predicted_label"])

        if actual == 1 and predicted == 1:
            baseline_tp += 1

        elif actual == 0 and predicted == 1:
            baseline_fp += 1

        elif actual == 0 and predicted == 0:
            baseline_tn += 1

        else:
            baseline_fn += 1

    baseline_accuracy = safe_percentage(
        baseline_tp + baseline_tn,
        total,
    )

    # --------------------------------------------------
    # CATEGORY-WISE DECISIONS
    # --------------------------------------------------

    category_results = defaultdict(
        lambda: Counter()
    )

    for row in records:

        category = row["category"]
        decision = row["uncertainty_decision"]

        category_results[category][decision] += 1

    # --------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("UNCERTAINTY DECISION DISTRIBUTION")
    print("=" * 70)

    print(f"Total images: {total}")

    print(
        f"ANOMALY SUSPECTED: {anomaly_suspected} "
        f"({safe_percentage(anomaly_suspected, total):.2f}%)"
    )

    print(
        f"MANUAL REVIEW: {manual_review} "
        f"({safe_percentage(manual_review, total):.2f}%)"
    )

    print(
        f"NORMAL CANDIDATE: {normal_candidate} "
        f"({safe_percentage(normal_candidate, total):.2f}%)"
    )

    # --------------------------------------------------
    # CATEGORY SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("CATEGORY-WISE UNCERTAINTY DECISIONS")
    print("=" * 70)

    print(
        f"{'Category':<20}"
        f"{'Total':>8}"
        f"{'Anomaly':>10}"
        f"{'Review':>10}"
        f"{'Normal':>10}"
    )

    print("-" * 58)

    for category in sorted(category_results):

        counts = category_results[category]

        category_total = sum(counts.values())

        print(
            f"{category:<20}"
            f"{category_total:>8}"
            f"{counts['ANOMALY SUSPECTED']:>10}"
            f"{counts['MANUAL REVIEW']:>10}"
            f"{counts['NORMAL CANDIDATE']:>10}"
        )

    # --------------------------------------------------
    # REVIEW OUTCOME SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("MANUAL REVIEW BREAKDOWN")
    print("=" * 70)

    print(f"Defective images sent for review: {review_defective}")
    print(f"Normal images sent for review: {review_normal}")

    # --------------------------------------------------
    # AUTOMATIC DECISION METRICS
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("AUTOMATIC DECISION RESULTS")
    print("=" * 70)

    print(f"Automatically decided: {automatically_decided}")
    print(f"Sent for manual review: {manual_review}")
    print(f"Automatic decision coverage: {coverage:.2f}%")

    if automatically_decided:

        print(
            f"Selective accuracy: "
            f"{selective_accuracy:.2f}%"
        )

    print("\nAUTOMATIC CONFUSION COUNTS")
    print("-" * 45)

    print(f"True positive: {tp}")
    print(f"False positive: {fp}")
    print(f"True negative: {tn}")
    print(f"False negative: {fn}")

    # --------------------------------------------------
    # ORIGINAL MODEL COMPARISON
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("ORIGINAL BINARY MODEL BASELINE")
    print("=" * 70)

    print(f"True positive: {baseline_tp}")
    print(f"False positive: {baseline_fp}")
    print(f"True negative: {baseline_tn}")
    print(f"False negative: {baseline_fn}")
    print(f"Original accuracy: {baseline_accuracy:.2f}%")

    # --------------------------------------------------
    # OUTPUT
    # --------------------------------------------------

    print("\nPer-image results saved:")
    print(OUTPUT_CSV)

    print("\nUncertainty policy evaluation completed.")
    print("=" * 70)

    print(
        "\nIMPORTANT: Normal-reference p-values are not "
        "probabilities of product defects."
    )

    print(
        "Selective accuracy excludes images assigned "
        "to MANUAL REVIEW."
    )


if __name__ == "__main__":
    main()
