
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SPLIT_PATH = (
    PROJECT_ROOT
    / "configs"
    / "bottle_calibration_split.json"
)

CALIBRATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "distribution_shift_calibration.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_CSV = (
    OUTPUT_DIR
    / "shift_baseline_leave_one_out.csv"
)

SHIFT_P_THRESHOLD = 0.05
REVIEW_P_THRESHOLD = 0.10

STATISTICS = {
    "mean": "patch_mean_distance",
    "median": "patch_median_distance",
    "p90": "patch_p90_distance",
    "p95": "patch_p95_distance",
    "p99": "patch_p99_distance",
    "maximum": "patch_max_distance",
}


# --------------------------------------------------
# LOAD AND VALIDATE CALIBRATION DATA
# --------------------------------------------------

def load_calibration_data():

    if not SPLIT_PATH.is_file():
        raise FileNotFoundError(SPLIT_PATH)

    if not CALIBRATION_CSV.is_file():
        raise FileNotFoundError(CALIBRATION_CSV)

    with open(
        SPLIT_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        split = json.load(file)

    expected_images = split["calibration_images"]

    if len(expected_images) != 42:
        raise ValueError(
            f"Expected 42 calibration images, "
            f"found {len(expected_images)}."
        )

    if len(expected_images) != len(set(expected_images)):
        raise ValueError(
            "Duplicate image names in calibration split."
        )

    memory_images = set(split["memory_bank_images"])

    if memory_images.intersection(expected_images):
        raise ValueError(
            "Calibration images overlap with memory bank images."
        )

    records = []

    with open(
        CALIBRATION_CSV,
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        required_columns = {
            "image",
            *STATISTICS.values(),
        }

        if (
            reader.fieldnames is None
            or not required_columns.issubset(
                set(reader.fieldnames)
            )
        ):
            raise ValueError(
                "Calibration CSV is missing required columns."
            )

        for row_number, row in enumerate(reader, start=2):

            image_name = row["image"]

            values = {}

            for statistic, column in STATISTICS.items():

                try:
                    value = float(row[column])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid {column} at row {row_number}."
                    ) from error

                if not np.isfinite(value):
                    raise ValueError(
                        f"Non-finite {column} at row {row_number}."
                    )

                values[statistic] = value

            records.append({
                "image": image_name,
                **values,
            })

    csv_images = [row["image"] for row in records]

    if len(records) != 42:
        raise ValueError(
            f"Expected 42 calibration records, found {len(records)}."
        )

    if len(csv_images) != len(set(csv_images)):
        raise ValueError(
            "Duplicate calibration CSV records detected."
        )

    if set(csv_images) != set(expected_images):
        raise ValueError(
            "Calibration CSV images do not match calibration split."
        )

    return records


# --------------------------------------------------
# LEAVE-ONE-OUT P-VALUE
# --------------------------------------------------

def calculate_loo_p_value(
    current_score,
    reference_scores,
):

    if len(reference_scores) != 41:
        raise ValueError(
            "Each evaluation must use exactly 41 reference scores."
        )

    exceedances = sum(
        reference_score >= current_score
        for reference_score in reference_scores
    )

    p_value = (
        1 + exceedances
    ) / (
        len(reference_scores) + 1
    )

    if p_value <= SHIFT_P_THRESHOLD:
        decision = "DISTRIBUTION SHIFT SUSPECTED"

    elif p_value <= REVIEW_P_THRESHOLD:
        decision = "MANUAL REVIEW"

    else:
        decision = "NO SIGNIFICANT SHIFT EVIDENCE"

    return p_value, exceedances, decision


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("=" * 80)
    print("PROMETHEUS-X | FULL NORMAL BASELINE LEAVE-ONE-OUT")
    print("=" * 80)

    records = load_calibration_data()

    calibration_count = len(records)

    print(f"\nNormal calibration images: {calibration_count}")
    print(f"Statistics evaluated: {len(STATISTICS)}")
    print(
        f"Expected evaluations: "
        f"{calibration_count * len(STATISTICS)}"
    )

    print("\nValidation configuration")
    print("-" * 50)

    print(f"Shift p-value threshold: {SHIFT_P_THRESHOLD}")
    print(f"Manual-review p-value threshold: {REVIEW_P_THRESHOLD}")
    print("Reference images per evaluation: 41")
    print("Self-reference exclusion: Enabled")

    # --------------------------------------------------
    # EVALUATE EVERY IMAGE AGAINST THE OTHER 41
    # --------------------------------------------------

    output_records = []

    statistic_results = defaultdict(list)

    print("\nEvaluating all normal calibration images...\n")

    for index, current_record in enumerate(
        records,
        start=1,
    ):

        image_name = current_record["image"]

        for statistic in STATISTICS:

            current_score = current_record[statistic]

            reference_scores = [
                row[statistic]
                for row in records
                if row["image"] != image_name
            ]

            p_value, exceedances, decision = (
                calculate_loo_p_value(
                    current_score,
                    reference_scores,
                )
            )

            result = {
                "image": image_name,
                "statistic": statistic,
                "score": current_score,
                "normal_reference_p_value": p_value,
                "calibration_exceedances": exceedances,
                "reference_count": len(reference_scores),
                "decision": decision,
            }

            output_records.append(result)
            statistic_results[statistic].append(result)

        if index % 5 == 0 or index == calibration_count:
            print(
                f"Processed {index}/{calibration_count} images"
            )

    # --------------------------------------------------
    # SAVE DETAILED CSV
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(output_records[0].keys())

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
        writer.writerows(output_records)

    # --------------------------------------------------
    # PRINT BASELINE SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 100)
    print("NORMAL BASELINE FALSE-ALERT COMPARISON")
    print("=" * 100)

    print(
        f"{'Statistic':<15}"
        f"{'Total':>8}"
        f"{'Shift':>12}"
        f"{'Review':>12}"
        f"{'No evidence':>15}"
        f"{'Alert rate':>14}"
    )

    print("-" * 82)

    summary = {}

    for statistic in STATISTICS:

        results = statistic_results[statistic]

        counts = Counter(
            row["decision"]
            for row in results
        )

        shift_count = counts[
            "DISTRIBUTION SHIFT SUSPECTED"
        ]

        review_count = counts[
            "MANUAL REVIEW"
        ]

        no_shift_count = counts[
            "NO SIGNIFICANT SHIFT EVIDENCE"
        ]

        alert_count = (
            shift_count + review_count
        )

        alert_rate = (
            alert_count / calibration_count * 100
        )

        summary[statistic] = {
            "total": calibration_count,
            "shift": shift_count,
            "review": review_count,
            "no_evidence": no_shift_count,
            "alert": alert_count,
            "alert_rate": alert_rate,
        }

        print(
            f"{statistic:<15}"
            f"{calibration_count:>8}"
            f"{shift_count:>12}"
            f"{review_count:>12}"
            f"{no_shift_count:>15}"
            f"{alert_rate:>13.2f}%"
        )

    # --------------------------------------------------
    # STATISTIC SCORE RANGES
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("NORMAL CALIBRATION SCORE RANGES")
    print("=" * 80)

    print(
        f"{'Statistic':<15}"
        f"{'Minimum':>15}"
        f"{'Median':>15}"
        f"{'Maximum':>15}"
    )

    print("-" * 60)

    for statistic in STATISTICS:

        scores = np.asarray(
            [
                row[statistic]
                for row in records
            ],
            dtype=np.float64,
        )

        print(
            f"{statistic:<15}"
            f"{np.min(scores):>15.8f}"
            f"{np.median(scores):>15.8f}"
            f"{np.max(scores):>15.8f}"
        )

    # --------------------------------------------------
    # VALIDATE OUTPUT RECORD COUNT
    # --------------------------------------------------

    expected_count = (
        calibration_count * len(STATISTICS)
    )

    if len(output_records) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} results, "
            f"generated {len(output_records)}."
        )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("NORMAL BASELINE EVALUATION COMPLETED")
    print("=" * 80)

    print(f"Images evaluated: {calibration_count}")
    print(f"Statistics evaluated: {len(STATISTICS)}")
    print(f"Total evaluations: {len(output_records)}")
    print("Reference samples per evaluation: 41")
    print(f"Output CSV: {OUTPUT_CSV}")

    print("\nImportant limitations:")

    print(
        "Leave-one-out results estimate normal reference "
        "false-alert behaviour."
    )

    print(
        "They are not independent real-camera validation."
    )

    print(
        "Do not select thresholds based only on this calibration set."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()
