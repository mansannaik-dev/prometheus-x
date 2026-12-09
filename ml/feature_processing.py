
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_extractor import ResNet18FeatureExtractor


class FeatureProcessor(nn.Module):
    """
    Combines multi-scale ResNet18 features into
    high-resolution spatial feature patches.
    """

    def __init__(self):
        super().__init__()

        self.feature_extractor = ResNet18FeatureExtractor()

    def forward(self, images):

        with torch.no_grad():

            stem, feature1, feature2 = (
                self.feature_extractor(images)
            )

            target_size = stem.shape[-2:]

            feature1_resized = F.interpolate(
                feature1,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )

            feature2_resized = F.interpolate(
                feature2,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )

            combined_features = torch.cat(
                [
                    stem,
                    feature1_resized,
                    feature2_resized,
                ],
                dim=1,
            )

            combined_features = F.normalize(
                combined_features,
                p=2,
                dim=1,
            )

        return combined_features


if __name__ == "__main__":

    model = FeatureProcessor()
    model.eval()

    sample_images = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        features = model(sample_images)

    patches = features.permute(
        0, 2, 3, 1
    ).reshape(
        -1,
        features.shape[1],
    )

    print("=" * 55)
    print("PROMETHEUS-X | HIGH-RESOLUTION FEATURE PROCESSING")
    print("=" * 55)

    print("Input shape:", sample_images.shape)
    print("Combined feature shape:", features.shape)
    print("Patch matrix shape:", patches.shape)
    print("Feature dimension:", patches.shape[1])

    print("\nFeature processing test completed.")
    print("=" * 55)
