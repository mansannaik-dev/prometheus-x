
import csv
import json
import math
from pathlib import Path


class NormalReferenceUncertainty:
    """
    Evaluates how unusual an anomaly score is compared
    with scores from normal calibration images.

    This produces an empirical upper-tail p-value.
    It does NOT produce the probability that a product
    is defective.

    Decisions:
        ANOMALY SUSPECTED
        MANUAL REVIEW
        NORMAL CANDIDATE
    """

    def __init__(
        self,
        calibration_scores: list[float],
        anomaly_p_threshold: float = 0.05,
        review_p_threshold: float = 0.10,
    ):

        if not calibration_scores:
            raise ValueError(
                "Calibration scores cannot be empty."
            )

        if not (
            0.0 < anomaly_p_threshold
            < review_p_threshold
            < 1.0
        ):
            raise ValueError(
                "Thresholds must satisfy "
                "0 < anomaly threshold < review threshold < 1."
            )

        validated_scores = []

        for index, value in enumerate(calibration_scores):

            try:
                score = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid calibration score at index {index}."
                ) from error

            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite calibration score at index {index}."
                )

            validated_scores.append(score)

        self.calibration_scores = validated_scores
        self.calibration_count = len(validated_scores)

        self.anomaly_p_threshold = anomaly_p_threshold
        self.review_p_threshold = review_p_threshold

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        anomaly_p_threshold: float = 0.05,
        review_p_threshold: float = 0.10,
    ):
        """
        Load normal calibration scores from a CSV file.

        Required CSV column:
            anomaly_score
        """

        csv_path = Path(csv_path)

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Calibration CSV not found: {csv_path}"
            )

        scores = []

        with open(
            csv_path,
            "r",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            if (
                reader.fieldnames is None
                or "anomaly_score" not in reader.fieldnames
            ):
                raise ValueError(
                    "CSV must contain an 'anomaly_score' column."
                )

            for row_number, row in enumerate(
                reader,
                start=2,
            ):

                try:
                    score = float(row["anomaly_score"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid anomaly score at CSV row {row_number}."
                    ) from error

                if not math.isfinite(score):
                    raise ValueError(
                        f"Non-finite score at CSV row {row_number}."
                    )

                scores.append(score)

        if not scores:
            raise ValueError(
                "Calibration CSV contains no score records."
            )

        return cls(
            calibration_scores=scores,
            anomaly_p_threshold=anomaly_p_threshold,
            review_p_threshold=review_p_threshold,
        )

    def evaluate(self, anomaly_score: float) -> dict:
        """
        Evaluate one new anomaly score.

        Empirical upper-tail p-value:

        p = (1 + number of calibration scores >= new score)
            / (number of calibration scores + 1)

        Larger anomaly scores generally produce smaller
        p-values.
        """

        try:
            score = float(anomaly_score)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Anomaly score must be numeric."
            ) from error

        if not math.isfinite(score):
            raise ValueError(
                "Anomaly score must be finite."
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

        if p_value <= self.anomaly_p_threshold:
            decision = "ANOMALY SUSPECTED"

        elif p_value <= self.review_p_threshold:
            decision = "MANUAL REVIEW"

        else:
            decision = "NORMAL CANDIDATE"

        return {
            "anomaly_score": score,
            "normal_reference_p_value": round(
                p_value,
                6,
            ),
            "calibration_count": self.calibration_count,
            "calibration_scores_greater_or_equal": (
                exceedance_count
            ),
            "decision": decision,
        }


# --------------------------------------------------
# BASIC MODULE TEST
# --------------------------------------------------

def main():

    project_root = Path(__file__).resolve().parent.parent

    calibration_path = (
        project_root
        / "outputs"
        / "calibration_scores.csv"
    )

    threshold_path = (
        project_root
        / "configs"
        / "bottle_threshold.json"
    )

    print("=" * 65)
    print("PROMETHEUS-X | UNCERTAINTY EVALUATOR")
    print("=" * 65)

    if not threshold_path.is_file():
        raise FileNotFoundError(
            f"Threshold configuration not found: {threshold_path}"
        )

    with open(
        threshold_path,
        "r",
        encoding="utf-8",
    ) as config_file:

        threshold_config = json.load(config_file)

    uncertainty = NormalReferenceUncertainty.from_csv(
        calibration_path
    )

    existing_threshold = float(
        threshold_config["threshold"]
    )

    print(
        f"\nCalibration samples: "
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

    print(
        f"Existing image threshold: "
        f"{existing_threshold:.6f}"
    )

    print("\nTHRESHOLD DIAGNOSTIC")
    print("-" * 45)

    result = uncertainty.evaluate(
        existing_threshold
    )

    print(
        f"Input anomaly score: "
        f"{result['anomaly_score']:.6f}"
    )

    print(
        f"Calibration scores >= input: "
        f"{result['calibration_scores_greater_or_equal']}"
    )

    print(
        f"Normal-reference p-value: "
        f"{result['normal_reference_p_value']:.6f}"
    )

    print(
        f"Decision: {result['decision']}"
    )

    print("\nNote:")
    print(
        "This is a calibration-threshold diagnostic, "
        "not a prediction for a new product image."
    )

    print(
        "The p-value is not the probability that "
        "a product is defective."
    )

    print("\nUncertainty evaluator initialized successfully.")
    print("=" * 65)


if __name__ == "__main__":
    main()
