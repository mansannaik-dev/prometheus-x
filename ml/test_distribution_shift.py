
import unittest
from pathlib import Path

import numpy as np

from ml.distribution_shift import DistributionShiftDetector


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "bottle_distribution_shift.json"
)

CALIBRATION_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "distribution_shift_calibration.csv"
)


class TestDistributionShiftDetector(unittest.TestCase):

    def setUp(self):

        # Synthetic normal reference scores.
        # Values range from 0.01 to 0.42.
        self.calibration_scores = [
            index / 100
            for index in range(1, 43)
        ]

        self.detector = DistributionShiftDetector(
            calibration_scores=self.calibration_scores
        )

    # --------------------------------------------------
    # TEST 1: DISTRIBUTION SHIFT SUSPECTED
    # --------------------------------------------------

    def test_distribution_shift_suspected(self):

        result = self.detector.evaluate(0.50)

        self.assertEqual(
            result["decision"],
            "DISTRIBUTION SHIFT SUSPECTED",
        )

        self.assertAlmostEqual(
            result["normal_reference_p_value"],
            1 / 43,
            places=6,
        )

    # --------------------------------------------------
    # TEST 2: MANUAL REVIEW
    # --------------------------------------------------

    def test_manual_review(self):

        result = self.detector.evaluate(0.40)

        self.assertEqual(
            result["decision"],
            "MANUAL REVIEW",
        )

        self.assertAlmostEqual(
            result["normal_reference_p_value"],
            4 / 43,
            places=6,
        )

    # --------------------------------------------------
    # TEST 3: NO SIGNIFICANT SHIFT EVIDENCE
    # --------------------------------------------------

    def test_no_significant_shift_evidence(self):

        result = self.detector.evaluate(0.01)

        self.assertEqual(
            result["decision"],
            "NO SIGNIFICANT SHIFT EVIDENCE",
        )

        self.assertEqual(
            result["normal_reference_p_value"],
            1.0,
        )

    # --------------------------------------------------
    # TEST 4: EMPIRICAL P-VALUE CALCULATION
    # --------------------------------------------------

    def test_empirical_p_value(self):

        result = self.detector.evaluate(0.50)

        self.assertEqual(
            result["calibration_count"],
            42,
        )

        self.assertEqual(
            result["calibration_scores_greater_or_equal"],
            0,
        )

        expected_p_value = 1 / 43

        self.assertAlmostEqual(
            result["normal_reference_p_value"],
            expected_p_value,
            places=6,
        )

    # --------------------------------------------------
    # TEST 5: PATCH DISTANCE PERCENTILE
    # --------------------------------------------------

    def test_patch_distance_percentile(self):

        patch_distances = [
            0.10,
            0.20,
            0.30,
            0.40,
            0.50,
        ]

        shift_score = self.detector.calculate_shift_score(
            patch_distances
        )

        self.assertAlmostEqual(
            shift_score,
            0.48,
            places=6,
        )

    # --------------------------------------------------
    # TEST 6: REAL CALIBRATION CSV LOADING
    # --------------------------------------------------

    def test_real_calibration_loading(self):

        self.assertTrue(
            CONFIG_PATH.is_file(),
            "Distribution-shift configuration not found.",
        )

        self.assertTrue(
            CALIBRATION_CSV.is_file(),
            "Distribution-shift calibration CSV not found.",
        )

        real_detector = (
            DistributionShiftDetector.from_files(
                CONFIG_PATH,
                CALIBRATION_CSV,
            )
        )

        self.assertEqual(
            real_detector.calibration_count,
            42,
        )

        self.assertEqual(
            real_detector.configuration["feature_dimension"],
            256,
        )

    # --------------------------------------------------
    # TEST 7: REAL REFERENCE P95 DIAGNOSTIC
    # --------------------------------------------------

    def test_real_reference_p95_diagnostic(self):

        real_detector = (
            DistributionShiftDetector.from_files(
                CONFIG_PATH,
                CALIBRATION_CSV,
            )
        )

        reference_p95 = float(
            real_detector.configuration[
                "reference_statistics"
            ]["p95"]
        )

        result = real_detector.evaluate(
            reference_p95
        )

        self.assertEqual(
            result["calibration_scores_greater_or_equal"],
            3,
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

    # --------------------------------------------------
    # TEST 8: EMPTY CALIBRATION SCORES
    # --------------------------------------------------

    def test_empty_calibration_scores_rejected(self):

        with self.assertRaises(ValueError):
            DistributionShiftDetector([])

    # --------------------------------------------------
    # TEST 9: INVALID CALIBRATION SCORE
    # --------------------------------------------------

    def test_non_finite_calibration_scores_rejected(self):

        with self.assertRaises(ValueError):
            DistributionShiftDetector(
                [0.01, float("nan"), 0.03]
            )

        with self.assertRaises(ValueError):
            DistributionShiftDetector(
                [0.01, float("inf"), 0.03]
            )

    # --------------------------------------------------
    # TEST 10: NEGATIVE CALIBRATION SCORE
    # --------------------------------------------------

    def test_negative_calibration_scores_rejected(self):

        with self.assertRaises(ValueError):
            DistributionShiftDetector(
                [0.01, -0.02, 0.03]
            )

    # --------------------------------------------------
    # TEST 11: INVALID THRESHOLD ORDER
    # --------------------------------------------------

    def test_invalid_threshold_order_rejected(self):

        with self.assertRaises(ValueError):
            DistributionShiftDetector(
                calibration_scores=self.calibration_scores,
                shift_p_threshold=0.10,
                review_p_threshold=0.05,
            )

    # --------------------------------------------------
    # TEST 12: INVALID PERCENTILE
    # --------------------------------------------------

    def test_invalid_shift_percentile_rejected(self):

        with self.assertRaises(ValueError):
            DistributionShiftDetector(
                calibration_scores=self.calibration_scores,
                shift_percentile=100.0,
            )

    # --------------------------------------------------
    # TEST 13: EMPTY PATCH DISTANCES
    # --------------------------------------------------

    def test_empty_patch_distances_rejected(self):

        with self.assertRaises(ValueError):
            self.detector.calculate_shift_score([])

    # --------------------------------------------------
    # TEST 14: MULTIDIMENSIONAL PATCH DISTANCES
    # --------------------------------------------------

    def test_multidimensional_patch_distances_rejected(self):

        with self.assertRaises(ValueError):
            self.detector.calculate_shift_score(
                [[0.01, 0.02], [0.03, 0.04]]
            )

    # --------------------------------------------------
    # TEST 15: INVALID PATCH DISTANCES
    # --------------------------------------------------

    def test_invalid_patch_distances_rejected(self):

        with self.assertRaises(ValueError):
            self.detector.calculate_shift_score(
                [0.01, float("nan"), 0.03]
            )

        with self.assertRaises(ValueError):
            self.detector.calculate_shift_score(
                [0.01, -0.02, 0.03]
            )

    # --------------------------------------------------
    # TEST 16: INVALID INCOMING SHIFT SCORE
    # --------------------------------------------------

    def test_invalid_incoming_shift_score_rejected(self):

        with self.assertRaises(ValueError):
            self.detector.evaluate("invalid")

        with self.assertRaises(ValueError):
            self.detector.evaluate(float("nan"))

        with self.assertRaises(ValueError):
            self.detector.evaluate(float("inf"))

        with self.assertRaises(ValueError):
            self.detector.evaluate(-0.01)


if __name__ == "__main__":

    print("=" * 65)
    print("PROMETHEUS-X | DISTRIBUTION SHIFT UNIT TESTS")
    print("=" * 65)

    unittest.main(verbosity=2)
