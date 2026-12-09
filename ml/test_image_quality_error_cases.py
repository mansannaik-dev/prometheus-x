
from pathlib import Path

from ml.image_quality import ImageQualityValidator


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "image_quality_error_cases"
)


def run_test(
    validator,
    test_name,
    image_path,
    expected_issue,
):

    result = validator.validate_path(image_path)

    passed = (
        result["status"] == "MANUAL_REVIEW"
        and expected_issue in result["issues"]
        and result["is_acceptable"] is False
    )

    print(f"\nTest: {test_name}")
    print(f"Result: {'PASS' if passed else 'FAIL'}")
    print(f"Status: {result['status']}")
    print(f"Expected issue: {expected_issue}")
    print(f"Detected issues: {result['issues']}")

    if result["metrics"] != {}:
        print("Unexpected metrics:", result["metrics"])

    return passed


def main():

    print("=" * 65)
    print("PROMETHEUS-X | IMAGE QUALITY ERROR HANDLING TEST")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    validator = ImageQualityValidator()

    # --------------------------------------------------
    # TEST 1: MISSING IMAGE
    # --------------------------------------------------

    missing_image = (
        OUTPUT_DIR / "missing_image.png"
    )

    # Ensure that the test file really does not exist.
    if missing_image.exists():
        missing_image.unlink()

    # --------------------------------------------------
    # TEST 2: CORRUPTED IMAGE
    # --------------------------------------------------

    corrupted_image = (
        OUTPUT_DIR / "corrupted_image.png"
    )

    corrupted_image.write_bytes(
        b"This file is not a valid PNG image."
    )

    # --------------------------------------------------
    # RUN TESTS
    # --------------------------------------------------

    passed_count = 0
    failed_count = 0

    test_cases = [
        (
            "Missing image",
            missing_image,
            "IMAGE_FILE_NOT_FOUND",
        ),
        (
            "Corrupted image",
            corrupted_image,
            "INVALID_OR_UNREADABLE_IMAGE",
        ),
    ]

    for test_name, image_path, expected_issue in test_cases:

        passed = run_test(
            validator,
            test_name,
            image_path,
            expected_issue,
        )

        if passed:
            passed_count += 1
        else:
            failed_count += 1

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("ERROR HANDLING TEST SUMMARY")
    print("=" * 65)

    print(f"Total tests: {len(test_cases)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    if failed_count == 0:
        print("\nAll error handling tests passed.")
    else:
        print("\nSome error handling tests failed.")

    print("=" * 65)


if __name__ == "__main__":
    main()
