
import unittest
from pathlib import Path

from ml.uncertainty import NormalReferenceUncertainty


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CALIBRATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "calibration_scores.csv"
)


class TestNormalReferenceUncertainty(unittest.TestCase):

    def setUp(self):

        # 42 deterministic calibration scores.
        # Values range from 0.01 to 0.42.
        self.calibration_scores = [
            index / 100
            for index in range(1, 43)
        ]

        self.evaluator = NormalReferenceUncertainty(
            calibration_scores=self.calibration_scores
        )

    def test_anomaly_suspected(self):

        result = self.evaluator.evaluate(0.50)

        self.assertEqual(
            result["decision"],
            "ANOMALY SUSPECTED",
        )

        self.assertAlmostEqual(
            result["normal_reference_p_value"],
            1 / 43,
            places=6,
        )

    def test_manual_review(self):

        result = self.evaluator.evaluate(0.40)

        self.assertEqual(
            result["decision"],
            "MANUAL REVIEW",
        )

        self.assertAlmostEqual(
            result["normal_reference_p_value"],
            4 / 43,
            places=6,
        )

    def test_normal_candidate(self):

        result = self.evaluator.evaluate(0.01)

        self.assertEqual(
            result["decision"],
            "NORMAL CANDIDATE",
        )

        self.assertEqual(
            result["normal_reference_p_value"],
            1.0,
        )

    def test_equal_scores_are_counted(self):

        result = self.evaluator.evaluate(0.40)

        # Calibration values 0.40, 0.41 and 0.42
        # are greater than or equal to the input.
        self.assertEqual(
            result["calibration_scores_greater_or_equal"],
            3,
        )

    def test_result_contains_calibration_count(self):

        result = self.evaluator.evaluate(0.50)

        self.assertEqual(
            result["calibration_count"],
            42,
        )

    def test_real_calibration_csv_loading(self):

        self.assertTrue(
            CALIBRATION_CSV.is_file(),
            "Calibration CSV does not exist.",
        )

        real_evaluator = (
            NormalReferenceUncertainty.from_csv(
                CALIBRATION_CSV
            )
        )

        self.assertEqual(
            real_evaluator.calibration_count,
            42,
        )

        result = real_evaluator.evaluate(
            0.11359445750713348
        )

        self.assertAlmostEqual(
            result["normal_reference_p_value"],
            4 / 43,
            places=6,
        )

        self.assertEqual(
            result["decision"],
            "MANUAL REVIEW",
        )

    def test_empty_calibration_scores_rejected(self):

        with self.assertRaises(ValueError):
            NormalReferenceUncertainty([])

    def test_invalid_anomaly_score_rejected(self):

        with self.assertRaises(ValueError):
            self.evaluator.evaluate("invalid")

    def test_non_finite_anomaly_score_rejected(self):

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(float("nan"))

        with self.assertRaises(ValueError):
            self.evaluator.evaluate(float("inf"))

    def test_invalid_calibration_scores_rejected(self):

        with self.assertRaises(ValueError):
            NormalReferenceUncertainty(
                [0.1, float("nan"), 0.2]
            )

    def test_invalid_threshold_order_rejected(self):

        with self.assertRaises(ValueError):
            NormalReferenceUncertainty(
                calibration_scores=self.calibration_scores,
                anomaly_p_threshold=0.10,
                review_p_threshold=0.05,
            )


if __name__ == "__main__":

    print("=" * 65)
    print("PROMETHEUS-X | UNCERTAINTY UNIT TESTS")
    print("=" * 65)

    unittest.main(verbosity=2)

