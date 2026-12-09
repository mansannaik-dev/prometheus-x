
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly_detector import AnomalyDetector


DATA_DIR = PROJECT_ROOT / "data" / "bottle" / "test"


def find_first_image(folder):

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    images = sorted(
        list(folder.glob("*.png"))
        + list(folder.glob("*.jpg"))
        + list(folder.glob("*.jpeg"))
    )

    if not images:
        raise RuntimeError(
            f"No images found in: {folder}"
        )

    return images[0]


def main():

    print("=" * 55)
    print("PROMETHEUS-X | NORMAL VS DEFECTIVE COMPARISON")
    print("=" * 55)

    good_image = find_first_image(DATA_DIR / "good")

    defective_image = find_first_image(
        DATA_DIR / "broken_large"
    )

    detector = AnomalyDetector()

    print("\nProcessing normal bottle...")
    _, good_map, good_score = detector.predict(good_image)

    print("Processing defective bottle...")
    _, defective_map, defective_score = detector.predict(
        defective_image
    )

    print("\n" + "=" * 55)
    print("COMPARISON RESULTS")
    print("=" * 55)

    print("Normal image:", good_image.name)
    print("Normal anomaly score:", round(good_score, 6))

    print("\nDefective image:", defective_image.name)
    print(
        "Defective anomaly score:",
        round(defective_score, 6)
    )

    difference = defective_score - good_score

    print("\nScore difference:", round(difference, 6))

    if difference > 0:
        print("Observation: Defective image has a higher score.")
    elif difference < 0:
        print("Observation: Normal image has a higher score.")
    else:
        print("Observation: Both images have equal scores.")

    print("\nIMPORTANT:")
    print("This is a two-image preliminary comparison.")
    print("It does not establish model accuracy or a decision threshold.")

    print("\nComparison test completed.")
    print("=" * 55)


if __name__ == "__main__":
    main()
