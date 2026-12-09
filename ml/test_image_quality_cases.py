
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

from ml.image_quality import ImageQualityValidator


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_IMAGE = (
    PROJECT_ROOT
    / "data"
    / "bottle"
    / "test"
    / "good"
    / "000.png"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "image_quality_test_cases"
)


def create_test_images():

    if not SOURCE_IMAGE.is_file():
        raise FileNotFoundError(
            f"Source image not found: {SOURCE_IMAGE}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    original = Image.open(
        SOURCE_IMAGE
    ).convert("RGB")

    test_cases = {
        "normal_control": (
            original.copy(),
            None,
        ),

        "blurred": (
            original.filter(
                ImageFilter.GaussianBlur(radius=12)
            ),
            "POSSIBLY_BLURRY",
        ),

        "too_dark": (
            ImageEnhance.Brightness(
                original
            ).enhance(0.12),
            "TOO_DARK",
        ),

        "too_bright": (
            ImageEnhance.Brightness(
                original
            ).enhance(2.2),
            "TOO_BRIGHT",
        ),

        "low_resolution": (
            original.resize(
                (128, 128),
                Image.Resampling.LANCZOS,
            ),
            "LOW_RESOLUTION",
        ),
    }

    generated_cases = {}

    for case_name, (test_image, expected_issue) in test_cases.items():

        image_path = (
            OUTPUT_DIR / f"{case_name}.png"
        )

        test_image.save(image_path)

        generated_cases[case_name] = (
            image_path,
            expected_issue,
        )

        print(f"Created: {image_path.name}")

    return generated_cases


def main():

    print("=" * 65)
    print("PROMETHEUS-X | IMAGE QUALITY STRESS TEST")
    print("=" * 65)

    validator = ImageQualityValidator()

    test_cases = create_test_images()

    passed_count = 0
    failed_count = 0

    print("\nRUNNING QUALITY TESTS")
    print("-" * 65)

    for case_name, (
        image_path,
        expected_issue,
    ) in test_cases.items():

        result = validator.validate_path(
            image_path
        )

        detected_issues = result["issues"]

        if expected_issue is None:

            # The original control image should pass.
            test_passed = (
                result["is_acceptable"]
                and not detected_issues
            )

        else:

            # The expected quality problem must be detected.
            test_passed = (
                expected_issue in detected_issues
            )

        if test_passed:
            passed_count += 1
            test_status = "PASS"
        else:
            failed_count += 1
            test_status = "FAIL"

        print(f"\nTest case: {case_name}")
        print(f"Test result: {test_status}")
        print(f"Validator status: {result['status']}")

        print(
            f"Expected issue: "
            f"{expected_issue or 'NONE'}"
        )

        print(
            f"Detected issues: "
            f"{detected_issues or 'NONE'}"
        )

        metrics = result["metrics"]

        if metrics:
            print(
                f"Resolution: "
                f"{metrics['width']} x {metrics['height']}"
            )

            print(
                f"Blur score: "
                f"{metrics['blur_score']}"
            )

            print(
                f"Brightness: "
                f"{metrics['brightness_mean']}"
            )

    print("\n" + "=" * 65)
    print("STRESS TEST SUMMARY")
    print("=" * 65)

    print(f"Total test cases: {len(test_cases)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    print(f"\nTest images saved in: {OUTPUT_DIR}")

    if failed_count == 0:
        print("\nAll quality stress tests passed.")
    else:
        print("\nSome quality stress tests failed.")
        print("Review the individual test results.")

    print("=" * 65)


if __name__ == "__main__":
    main()
