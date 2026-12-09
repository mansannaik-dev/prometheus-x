
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_processing import FeatureProcessor
from ml.anomaly_scorer import NearestNeighborAnomalyScorer


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

MEMORY_BANK_PATH = PROJECT_ROOT / "models" / "bottle_memory_bank_calibrated.pt"
THRESHOLD_PATH = PROJECT_ROOT / "configs" / "bottle_threshold.json"

TEST_IMAGE_PATH = PROJECT_ROOT / "data" / "bottle" / "test" / "good" / "000.png"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")


# --------------------------------------------------
# ANOMALY DETECTOR
# --------------------------------------------------

class AnomalyDetector:

    def __init__(self):
        if not MEMORY_BANK_PATH.exists():
            raise FileNotFoundError(
                f"Memory bank not found: {MEMORY_BANK_PATH}"
            )

        if not THRESHOLD_PATH.exists():
            raise FileNotFoundError(
                f"Threshold configuration not found: {THRESHOLD_PATH}"
            )

        with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
            threshold_config = json.load(file)

        self.threshold = float(threshold_config["threshold"])

        self.feature_processor = FeatureProcessor().to(DEVICE)
        self.feature_processor.eval()

        self.scorer = NearestNeighborAnomalyScorer(
            str(MEMORY_BANK_PATH)
        )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

        print("Calibrated memory bank loaded.")
        print(f"Detection threshold: {self.threshold:.6f}")

    @torch.no_grad()
    def predict(self, image_path):

        image = Image.open(image_path).convert("RGB")
        original_image = image.copy()

        input_tensor = self.transform(image).unsqueeze(0).to(DEVICE)

        feature_map = self.feature_processor(input_tensor)

        batch_size, channels, height, width = feature_map.shape

        patches = (
            feature_map
            .permute(0, 2, 3, 1)
            .reshape(-1, channels)
        )

        patch_scores = self.scorer.score_patches(patches)

        # Use the same scoring method used during calibration.
        image_score = patch_scores.max().item()

        anomaly_map = patch_scores.reshape(height, width)

        anomaly_map = torch.nn.functional.interpolate(
            anomaly_map.unsqueeze(0).unsqueeze(0),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        ).squeeze()

        if image_score > self.threshold:
            decision = "ANOMALY SUSPECTED"
        else:
            decision = "NORMAL CANDIDATE"

        return (
            original_image,
            anomaly_map.cpu(),
            image_score,
            decision,
            self.threshold
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("PROMETHEUS-X | CALIBRATED ANOMALY DETECTION")
    print("=" * 60)

    if not TEST_IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Test image not found: {TEST_IMAGE_PATH}"
        )

    detector = AnomalyDetector()

    original_image, anomaly_map, image_score, decision, threshold = (
        detector.predict(TEST_IMAGE_PATH)
    )

    score_map_path = OUTPUT_DIR / "anomaly_score_map.pt"

    torch.save(anomaly_map, score_map_path)

    print("\nDETECTION RESULT")
    print("-" * 40)
    print(f"Test image: {TEST_IMAGE_PATH.name}")
    print(f"Original image size: {original_image.size}")
    print(f"Anomaly map size: {tuple(anomaly_map.shape)}")
    print(f"Image anomaly score: {image_score:.6f}")
    print(f"Calibrated threshold: {threshold:.6f}")
    print(f"Decision: {decision}")

    print("\nOUTPUT FILES")
    print("-" * 40)
    print(f"Score map: {score_map_path}")
    print("\nCalibrated detection completed.")


if __name__ == "__main__":
    main()
