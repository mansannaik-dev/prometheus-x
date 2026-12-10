
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import math


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "shift_statistics_leave_one_out.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR
    / "shift_statistic_response_analysis.csv"
)

STATISTICS = [
    "mean",
    "median",
    "p90",
    "p95",
    "p99",
    "maximum",
]

CONDITIONS = [
    "original",
    "brightness_0.70",
    "brightness_1.30",
    "contrast_0.70",
    "contrast_1.30",
    "gaussian_blur_1.0",
    "gaussian_noise_std10",
]

DECISION_LEVELS = {
    "NO SIGNIFICANT SHIFT EVIDENCE": 0,
    "MANUAL REVIEW": 1,
    "DISTRIBUTION SHIFT SUSPECTED": 2,
}


# --------------------------------------------------
# LOAD AND VALIDATE EXISTING RESULTS
# --------------------------------------------------

def load_results():

    if not INPUT_CSV.is_file():
        raise FileNotFoundError(
            f"Input evaluation CSV not found: {INPUT_CSV}"
        )

    records = {}
    source_images = set()

    required_columns = {
        "source_image",
        "condition",
        "statistic",
        "score",
        "normal_reference_p_value",
        "decision",
        "reference_count",
    }

    with open(
        INPUT_CSV,
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        if (
            reader.fieldnames is None
            or not required_columns.issubset(
                set(reader.fieldnames)
            )
        ):
            raise ValueError(
                "Input CSV is missing required columns."
            )

        for row_number, row in enumerate(reader, start=2):

            source = row["source_image"]
            condition = row["condition"]
            statistic = row["statistic"]

            if condition not in CONDITIONS:
                raise ValueError(
                    f"Unknown condition at row {row_number}: {condition}"
                )

            if statistic not in STATISTICS:
                raise ValueError(
                    f"Unknown statistic at row {row_number}: {statistic}"
                )

            key = (
                source,
                statistic,
                condition,
            )

            if key in records:
                raise ValueError(
                    f"Duplicate evaluation record at row {row_number}: {key}"
                )

            try:
                score = float(row["score"])
                p_value = float(
                    row["normal_reference_p_value"]
                )
                reference_count = int(
                    row["reference_count"]
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid numeric value at row {row_number}."
                ) from error

            if (
                not math.isfinite(score)
                or not math.isfinite(p_value)
                or not 0 <= p_value <= 1
            ):
                raise ValueError(
                    f"Invalid score or p-value at row {row_number}."
                )

            if reference_count != 41:
                raise ValueError(
                    f"Expected 41 reference scores at row {row_number}."
                )

            decision = row["decision"]

            if decision not in DECISION_LEVELS:
                raise ValueError(
                    f"Unknown decision at row {row_number}: {decision}"
                )

            records[key] = {
                "score": score,
                "p_value": p_value,
                "decision": decision,
            }

            source_images.add(source)

    if len(source_images) != 10:
        raise ValueError(
            f"Expected 10 source images, found {len(source_images)}."
        )

    expected_records = (
        len(source_images)
        * len(STATISTICS)
        * len(CONDITIONS)
    )

    if len(records) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, "
            f"found {len(records)}."
        )

    return records, sorted(source_images)


# --------------------------------------------------
# ANALYZE PAIRED RESULTS
# --------------------------------------------------

def analyze_responses(records, source_images):

    summary_records = []

    print("\nCalculating paired responses...")

    for statistic in STATISTICS:

        for condition in CONDITIONS:

            if condition == "original":
                continue

            score_deltas = []
            percentage_changes = []
            p_value_deltas = []

            upward_decisions = 0
            downward_decisions = 0
            unchanged_decisions = 0

            more_unusual_count = 0
            less_unusual_count = 0

            newly_shifted_count = 0
            manual_review_count = 0
            shift_warning_count = 0
            no_evidence_count = 0

            for source in source_images:

                original_key = (
                    source,
                    statistic,
                    "original",
                )

                transformed_key = (
                    source,
                    statistic,
                    condition,
                )

                original = records[original_key]
                transformed = records[transformed_key]

                original_score = original["score"]
                transformed_score = transformed["score"]

                score_delta = (
                    transformed_score - original_score
                )

                score_deltas.append(score_delta)

                if abs(original_score) > 1e-12:

                    percentage_change = (
                        score_delta
                        / abs(original_score)
                    ) * 100.0

                    percentage_changes.append(
                        percentage_change
                    )

                p_delta = (
                    transformed["p_value"]
                    - original["p_value"]
                )

                p_value_deltas.append(p_delta)

                # Lower p-values mean greater unusualness.
                if p_delta < -1e-12:
                    more_unusual_count += 1

                elif p_delta > 1e-12:
                    less_unusual_count += 1

                original_level = DECISION_LEVELS[
                    original["decision"]
                ]

                transformed_level = DECISION_LEVELS[
                    transformed["decision"]
                ]

                if transformed_level > original_level:
                    upward_decisions += 1

                elif transformed_level < original_level:
                    downward_decisions += 1

                else:
                    unchanged_decisions += 1

                if (
                    transformed["decision"]
                    == "DISTRIBUTION SHIFT SUSPECTED"
                ):

                    shift_warning_count += 1

                    if (
                        original["decision"]
                        != "DISTRIBUTION SHIFT SUSPECTED"
                    ):
                        newly_shifted_count += 1

                elif (
                    transformed["decision"]
                    == "MANUAL REVIEW"
                ):

                    manual_review_count += 1

                else:

                    no_evidence_count += 1

            summary_records.append({
                "statistic": statistic,
                "condition": condition,
                "source_image_count": len(source_images),
                "mean_original_score": mean(
                    [
                        records[
                            (source, statistic, "original")
                        ]["score"]
                        for source in source_images
                    ]
                ),
                "mean_transformed_score": mean(
                    [
                        records[
                            (source, statistic, condition)
                        ]["score"]
                        for source in source_images
                    ]
                ),
                "mean_score_change": mean(score_deltas),
                "median_score_change": median(score_deltas),
                "mean_percentage_change": (
                    mean(percentage_changes)
                    if percentage_changes else 0.0
                ),
                "mean_p_value_change": mean(p_value_deltas),
                "more_unusual_count": more_unusual_count,
                "less_unusual_count": less_unusual_count,
                "decision_escalations": upward_decisions,
                "decision_de_escalations": downward_decisions,
                "unchanged_decisions": unchanged_decisions,
                "new_shift_warnings": newly_shifted_count,
                "total_shift_warnings": shift_warning_count,
                "manual_review_count": manual_review_count,
                "no_significant_shift_count": no_evidence_count,
            })

    return summary_records


# --------------------------------------------------
# SAVE SUMMARY CSV
# --------------------------------------------------

def save_results(summary_records):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(summary_records[0].keys())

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
        writer.writerows(summary_records)


# --------------------------------------------------
# DISPLAY COMPARISON
# --------------------------------------------------

def print_results(summary_records):

    for statistic in STATISTICS:

        print("\n" + "=" * 115)
        print(
            f"PAIRED RESPONSE ANALYSIS: {statistic.upper()}"
        )
        print("=" * 115)

        print(
            f"{'Condition':<25}"
            f"{'Mean Δ':>12}"
            f"{'Median Δ':>12}"
            f"{'Mean % Δ':>12}"
            f"{'P-value Δ':>12}"
            f"{'Escalated':>12}"
            f"{'New flags':>11}"
        )

        print("-" * 102)

        for row in summary_records:

            if row["statistic"] != statistic:
                continue

            print(
                f"{row['condition']:<25}"
                f"{row['mean_score_change']:>12.6f}"
                f"{row['median_score_change']:>12.6f}"
                f"{row['mean_percentage_change']:>11.2f}%"
                f"{row['mean_p_value_change']:>12.6f}"
                f"{row['decision_escalations']:>12}"
                f"{row['new_shift_warnings']:>11}"
            )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 80)
    print("PROMETHEUS-X | PAIRED SHIFT STATISTIC RESPONSE ANALYSIS")
    print("=" * 80)

    records, source_images = load_results()

    print(f"\nSource images: {len(source_images)}")
    print(f"Statistics: {len(STATISTICS)}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Input records: {len(records)}")

    print("\nPaired comparison configuration")
    print("-" * 50)
    print("Each transformed image is compared with its own original.")
    print("All comparisons retain the same leave-one-out reference.")
    print("No model or calibration thresholds are modified.")

    summary_records = analyze_responses(
        records,
        source_images,
    )

    if len(summary_records) != (
        len(STATISTICS) * (len(CONDITIONS) - 1)
    ):
        raise RuntimeError(
            "Unexpected paired summary record count."
        )

    save_results(summary_records)

    print_results(summary_records)

    print("\n" + "=" * 80)
    print("PAIRED RESPONSE ANALYSIS COMPLETED")
    print("=" * 80)

    print(f"Source images: {len(source_images)}")
    print(f"Statistics compared: {len(STATISTICS)}")
    print(
        f"Transformation conditions: "
        f"{len(CONDITIONS) - 1}"
    )
    print(f"Summary records: {len(summary_records)}")

    print(f"\nOutput CSV: {OUTPUT_CSV}")

    print("\nInterpretation:")
    print("A negative mean p-value change indicates greater unusualness.")
    print("Decision escalation means a move toward manual review or shift warning.")
    print("These paired synthetic results are exploratory, not real-camera validation.")

    print("=" * 80)


if __name__ == "__main__":
    main()
