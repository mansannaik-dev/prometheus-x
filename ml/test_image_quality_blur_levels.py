
from pathlib import Path

from PIL import Image, ImageFilter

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
    / "image_quality_blur_levels"
)

BLUR_RADII = [
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0,
    8.0,
]


def main():

    print("=" * 65)
    print("PROMETHEUS-X | BLUR SENSITIVITY EXPERIMENT")
    print("=" * 65)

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

    validator = ImageQualityValidator()

    print("\nCurrent minimum blur threshold: 15.0")
    print(f"Source image: {SOURCE_IMAGE.name}")

    print("\nBLUR SENSITIVITY RESULTS")
    print("-" * 65)

    print(
        f"{'Blur radius':<15}"
        f"{'Blur score':<15}"
        f"{'Status':<25}"
        f"{'Issues'}"
    )

    print("-" * 65)

    # --------------------------------------------------
    # ORIGINAL IMAGE CONTROL
    # --------------------------------------------------

    control_result = validator.validate_path(
        SOURCE_IMAGE
    )

    control_score = control_result["metrics"].get(
        "blur_score",
        "N/A",
    )

    print(
        f"{'Original':<15}"
        f"{str(control_score):<15}"
        f"{control_result['status']:<25}"
        f"{control_result['issues'] or 'NONE'}"
    )

    # --------------------------------------------------
    # PROGRESSIVELY BLURRED IMAGES
    # --------------------------------------------------

    for radius in BLUR_RADII:

        blurred_image = original.filter(
            ImageFilter.GaussianBlur(
                radius=radius
            )
        )

        image_path = (
            OUTPUT_DIR
            / f"blur_radius_{str(radius).replace('.', '_')}.png"
        )

        blurred_image.save(image_path)

        result = validator.validate_path(
            image_path
        )

        blur_score = result["metrics"].get(
            "blur_score",
            "N/A",
        )

        print(
            f"{radius:<15}"
            f"{str(blur_score):<15}"
            f"{result['status']:<25}"
            f"{result['issues'] or 'NONE'}"
        )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("BLUR SENSITIVITY EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"Original blur score: {control_score}")
    print("Configured blur threshold: 15.0")

    print(f"\nGenerated images: {len(BLUR_RADII)}")
    print(f"Output directory: {OUTPUT_DIR}")

    print(
        "\nInterpretation: Lower blur scores indicate "
        "less high-frequency image detail."
    )

    print(
        "These synthetic results measure threshold "
        "behaviour, not real-world blur accuracy."
    )

    print("=" * 65)


if __name__ == "__main__":
    main()
