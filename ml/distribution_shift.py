
import csv
import json
import math
from pathlib import Path

import numpy as np


class DistributionShiftDetector:
    """
    Detects unusual feature-distance distributions using
    normal calibration reference scores.

    Decisions:
        DISTRIBUTION SHIFT SUSPECTED
        MANUAL REVIEW
        NO SIGNIFICANT SHIFT EVIDENCE

    Empirical p-values measure unusualness relative to
    normal calibration data, not defect probabilities.
    """

    def __init__(
        self,
        calibration_scores: list[float],
        shift_percentile: float = 90.0,
        shift_p_threshold: float = 0.05,
        review_p_threshold: float = 0.10,
    ):

        if not calibration_scores:
            raise ValueError(
                "Calibration shift scores cannot be empty."
            )

        if not 0.0 < shift_percentile < 100.0:
            raise ValueError(
                "Shift percentile must be between 0 and 100."
            )

        if not (
            0.0 < shift_p_threshold
            < review_p_threshold
            < 1.0
        ):
            raise ValueError(
                "Thresholds must satisfy "
                "0 < shift threshold < review threshold < 1."
            )

        validated_scores = []

        for index, value in enumerate(calibration_scores):

            try:
                score = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid calibration shift score at index {index}."
                ) from error

            if not math.isfinite(score) or score < 0:
                raise ValueError(
                    f"Invalid calibration shift score at index {index}."
                )

            validated_scores.append(score)

        self.calibration_scores = validated_scores
        self.calibration_count = len(validated_scores)
        self.shift_percentile = float(shift_percentile)
        self.shift_p_threshold = float(shift_p_threshold)
        self.review_p_threshold = float(review_p_threshold)

    @classmethod
    def from_files(
        cls,
        config_path: str | Path,
        calibration_csv_path: str | Path,
        shift_p_threshold: float = 0.05,
        review_p_threshold: float = 0.10,
    ):

        config_path = Path(config_path)
        calibration_csv_path = Path(calibration_csv_path)

        if not config_path.is_file():
            raise FileNotFoundError(config_path)

        if not calibration_csv_path.is_file():
            raise FileNotFoundError(calibration_csv_path)

        with open(
            config_path,
            "r",
            encoding="utf-8",
        ) as config_file:
            configuration = json.load(config_file)

        required_fields = {
            "calibration_image_count",
            "shift_score_type",
            "feature_dimension",
            "reference_statistics",
            "shift_percentile",
        }

        missing_fields = required_fields - set(configuration)

        if missing_fields:
            raise ValueError(
                f"Configuration is missing fields: {sorted(missing_fields)}"
            )

        if not isinstance(
            configuration["reference_statistics"],
            dict,
        ):
            raise ValueError(
                "reference_statistics must be a dictionary."
            )

        shift_percentile = float(
            configuration["shift_percentile"]
        )

        if not math.isfinite(shift_percentile) or not (
            0.0 < shift_percentile < 100.0
        ):
            raise ValueError(
                "Configured shift_percentile must be between 0 and 100."
            )

        scores = []

        with open(
            calibration_csv_path,
            "r",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            if (
                reader.fieldnames is None
                or "shift_score" not in reader.fieldnames
            ):
                raise ValueError(
                    "Calibration CSV must contain a shift_score column."
                )

            for row_number, row in enumerate(reader, start=2):

                try:
                    score = float(row["shift_score"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid shift score at CSV row {row_number}."
                    ) from error

                if not math.isfinite(score) or score < 0:
                    raise ValueError(
                        f"Invalid shift score at CSV row {row_number}."
                    )

                scores.append(score)

        expected_count = int(
            configuration["calibration_image_count"]
        )

        if len(scores) != expected_count:
            raise ValueError(
                f"Expected {expected_count} calibration scores, "
                f"but found {len(scores)}."
            )

        detector = cls(
            calibration_scores=scores,
            shift_percentile=shift_percentile,
            shift_p_threshold=shift_p_threshold,
            review_p_threshold=review_p_threshold,
        )

        detector.configuration = configuration

        return detector

    def calculate_shift_score(self, patch_distances) -> float:
        """
        Calculate the configured percentile of patch distances.

        Tiny negative values caused by floating-point rounding
        are clamped to zero. Substantially negative values are
        rejected.
        """

        distances = np.asarray(
            patch_distances,
            dtype=np.float64,
        )

        if distances.ndim != 1:
            raise ValueError(
                "Patch distances must be a one-dimensional array."
            )

        if distances.size == 0:
            raise ValueError(
                "Patch distances cannot be empty."
            )

        if not np.all(np.isfinite(distances)):
            raise ValueError(
                "Patch distances contain non-finite values."
            )

        numerical_tolerance = 1e-5

        if np.any(distances < -numerical_tolerance):
            raise ValueError(
                "Patch distances contain invalid negative values."
            )

        distances = np.maximum(distances, 0.0)

        shift_score = np.percentile(
            distances,
            self.shift_percentile,
        )

        return float(shift_score)

    def evaluate(self, shift_score: float) -> dict:
        """
        Calculate the empirical upper-tail p-value:

        p = (1 + count(calibration_score >= shift_score))
            / (calibration_count + 1)
        """

        try:
            score = float(shift_score)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Shift score must be numeric."
            ) from error

        if not math.isfinite(score):
            raise ValueError(
                "Shift score must be finite."
            )

        if score < 0:
            raise ValueError(
                "Shift score cannot be negative."
            )

        exceedance_count = sum(
            calibration_score >= score
            for calibration_score in self.calibration_scores
        )

        p_value = (
            1 + exceedance_count
        ) / (
            self.calibration_count + 1
        )

        if p_value <= self.shift_p_threshold:
            decision = "DISTRIBUTION SHIFT SUSPECTED"

        elif p_value <= self.review_p_threshold:
            decision = "MANUAL REVIEW"

        else:
            decision = "NO SIGNIFICANT SHIFT EVIDENCE"

        return {
            "shift_score": score,
            "normal_reference_p_value": round(p_value, 6),
            "calibration_count": self.calibration_count,
            "calibration_scores_greater_or_equal": exceedance_count,
            "decision": decision,
        }


def main():

    project_root = Path(__file__).resolve().parent.parent

    config_path = (
        project_root
        / "configs"
        / "bottle_distribution_shift.json"
    )

    calibration_path = (
        project_root
        / "outputs"
        / "distribution_shift_calibration.csv"
    )

    print("=" * 70)
    print("PROMETHEUS-X | DISTRIBUTION SHIFT DETECTOR")
    print("=" * 70)

    detector = DistributionShiftDetector.from_files(
        config_path,
        calibration_path,
    )

    statistics = detector.configuration["reference_statistics"]

    print(f"\nNormal calibration images: {detector.calibration_count}")
    print(f"Feature dimension: {detector.configuration['feature_dimension']}")
    print(f"Shift percentile: P{detector.shift_percentile:g}")
    print(f"Shift p-value threshold: {detector.shift_p_threshold}")
    print(f"Manual-review p-value threshold: {detector.review_p_threshold}")

    diagnostic_key = f"p{int(detector.shift_percentile)}"

    if diagnostic_key in statistics:

        print(f"\nNORMAL REFERENCE {diagnostic_key.upper()} DIAGNOSTIC")
        print("-" * 45)

        result = detector.evaluate(
            float(statistics[diagnostic_key])
        )

        print(f"Shift score: {result['shift_score']:.8f}")
        print(
            "Calibration scores >= input: "
            f"{result['calibration_scores_greater_or_equal']}"
        )
        print(
            "Normal-reference p-value: "
            f"{result['normal_reference_p_value']:.6f}"
        )
        print(f"Decision: {result['decision']}")

    else:
        print(
            f"\nNo {diagnostic_key} reference statistic "
            "is available for diagnostic display."
        )

    print("\nDistribution-shift detector initialized successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()
