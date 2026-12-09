
import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights


class ResNet18FeatureExtractor(nn.Module):
    """
    Extract multi-scale visual features using pretrained ResNet18.
    """

    def __init__(self):
        super().__init__()

        backbone = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Early convolutional features: 112 x 112
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
        )

        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2

        # Freeze all pretrained parameters
        for parameter in self.parameters():
            parameter.requires_grad = False

        self.eval()

    def forward(self, images):

        stem_features = self.stem(images)

        x = self.maxpool(stem_features)

        feature_layer1 = self.layer1(x)
        feature_layer2 = self.layer2(feature_layer1)

        return stem_features, feature_layer1, feature_layer2


if __name__ == "__main__":

    device = torch.device("cpu")

    model = ResNet18FeatureExtractor().to(device)
    model.eval()

    sample_images = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        stem, feature1, feature2 = model(sample_images)

    print("=" * 55)
    print("PROMETHEUS-X | MULTI-SCALE FEATURE EXTRACTOR")
    print("=" * 55)

    print("Device:", device)
    print("Input shape:", sample_images.shape)
    print("Stem feature shape:", stem.shape)
    print("Layer 1 feature shape:", feature1.shape)
    print("Layer 2 feature shape:", feature2.shape)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Trainable parameters:", trainable_parameters)

    print("\nFeature extractor test completed.")
    print("=" * 55)
