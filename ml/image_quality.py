
from pathlib import Path

import cv2
import numpy as np

from PIL import Image, ImageOps
from PIL import UnidentifiedImageError


class ImageQualityValidator:
    """
    Checks whether an input image is suitable for inspection.

    Checks:
    1. Minimum image resolution
    2. Image blur
    3. Mean brightness
    4. Percentage of very bright pixels

    Thresholds are provisional and must be validated
    using representative inspection images.
    """

    def __init__(
        self,
        min_width: int = 224,
        min_height: int = 224,
        min_blur_score: float = 15.0,
        min_brightness: float = 30.0,
        max_brightness: float = 225.0,
        high_brightness_pixel_threshold: int = 245,
        max_high_brightness_percentage: float = 40.0,
    ):

        if min_width <= 0 or min_height <= 0:
            raise ValueError(
                "Minimum dimensions must be positive."
            )

        if min_blur_score < 0:
            raise ValueError(
                "Blur threshold cannot be negative."
            )

        if not 0 <= min_brightness < max_brightness <= 255:
            raise ValueError(
                "Brightness thresholds must satisfy "
                "0 <= minimum < maximum <= 255."
            )

        if not 0 <= high_brightness_pixel_threshold <= 255:
            raise ValueError(
                "High brightness pixel threshold must be "
                "between 0 and 255."
            )

        if not 0 <= max_high_brightness_percentage <= 100:
            raise ValueError(
                "High brightness percentage must be "
                "between 0 and 100."
            )

        self.min_width = min_width
        self.min_height = min_height
        self.min_blur_score = min_blur_score
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness

        self.high_brightness_pixel_threshold = (
            high_brightness_pixel_threshold
        )

        self.max_high_brightness_percentage = (
            max_high_brightness_percentage
        )

    def validate_path(self, image_path: str | Path) -> dict:
        """
        Validate an image from a file path.

        Returns:
        - is_acceptable
        - status
        - issues
        - metrics
        """

        image_path = Path(image_path)

        if not image_path.is_file():
            return {
                "is_acceptable": False,
                "status": "MANUAL_REVIEW",
                "issues": ["IMAGE_FILE_NOT_FOUND"],
                "metrics": {},
            }

        try:
            with Image.open(image_path) as opened_image:

                corrected_image = ImageOps.exif_transpose(
                    opened_image
                )

                rgb_image = corrected_image.convert("RGB")

                image_array = np.asarray(
                    rgb_image,
                    dtype=np.uint8,
                )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
        ):
            return {
                "is_acceptable": False,
                "status": "MANUAL_REVIEW",
                "issues": ["INVALID_OR_UNREADABLE_IMAGE"],
                "metrics": {},
            }

        height, width, _ = image_array.shape

        grayscale = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2GRAY,
        )

        # --------------------------------------------------
        # 1. RESOLUTION CHECK
        # --------------------------------------------------

        resolution_ok = (
            width >= self.min_width
            and height >= self.min_height
        )

        # --------------------------------------------------
        # 2. BLUR CHECK
        # --------------------------------------------------

        laplacian = cv2.Laplacian(
            grayscale,
            cv2.CV_64F,
        )

        blur_score = float(laplacian.var())

        blur_ok = (
            blur_score >= self.min_blur_score
        )

        # --------------------------------------------------
        # 3. MEAN BRIGHTNESS CHECK
        # --------------------------------------------------

        brightness_mean = float(
            np.mean(grayscale)
        )

        mean_brightness_ok = (
            self.min_brightness
            <= brightness_mean
            <= self.max_brightness
        )

        # --------------------------------------------------
        # 4. HIGH-BRIGHTNESS PIXEL CHECK
        # --------------------------------------------------

        high_brightness_percentage = float(
            np.mean(
                grayscale >= self.high_brightness_pixel_threshold
            ) * 100.0
        )

        high_brightness_ok = (
            high_brightness_percentage
            <= self.max_high_brightness_percentage
        )

        # --------------------------------------------------
        # COLLECT QUALITY ISSUES
        # --------------------------------------------------

        issues = []

        if not resolution_ok:
            issues.append("LOW_RESOLUTION")

        if not blur_ok:
            issues.append("POSSIBLY_BLURRY")

        if brightness_mean < self.min_brightness:
            issues.append("TOO_DARK")

        elif (
            brightness_mean > self.max_brightness
            or not high_brightness_ok
        ):
            issues.append("TOO_BRIGHT")

        is_acceptable = len(issues) == 0

        status = (
            "READY_FOR_INSPECTION"
            if is_acceptable
            else "MANUAL_REVIEW"
        )

        return {
            "is_acceptable": is_acceptable,
            "status": status,
            "issues": issues,
            "metrics": {
                "width": width,
                "height": height,
                "blur_score": round(blur_score, 4),
                "brightness_mean": round(
                    brightness_mean,
                    2,
                ),
                "high_brightness_pixel_percentage": round(
                    high_brightness_percentage,
                    2,
                ),
            },
        }


# --------------------------------------------------
# BASIC SMOKE TEST
# --------------------------------------------------

def main():

    project_root = Path(__file__).resolve().parent.parent

    sample_image = (
        project_root
        / "data"
        / "bottle"
        / "test"
        / "good"
        / "000.png"
    )

    print("=" * 60)
    print("PROMETHEUS-X | IMAGE QUALITY VALIDATION")
    print("=" * 60)

    validator = ImageQualityValidator()

    result = validator.validate_path(sample_image)

    print(f"\nImage: {sample_image.name}")
    print(f"Status: {result['status']}")
    print(f"Acceptable: {result['is_acceptable']}")

    print("\nQUALITY METRICS")
    print("-" * 40)

    for name, value in result["metrics"].items():
        print(f"{name}: {value}")

    print("\nQUALITY ISSUES")
    print("-" * 40)

    if result["issues"]:
        for issue in result["issues"]:
            print(f"- {issue}")
    else:
        print("No quality issues detected.")

    print("\nImage quality validation completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
