import torch
import torch.nn as nn
from torchvision import models

class MetaMobileNet(nn.Module):
    def __init__(self, num_classes=10, weights=None):
        super().__init__()

        # Load backbone (MobileNetV3-Small)
        backbone = models.mobilenet_v3_small(weights=weights)

        # Keep only the feature extractor
        self.features = backbone.features  # all conv blocks

        # Final conv output channels = 576
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        #  Define classifier inside same module (so higher can patch it)
        self.classifier = nn.Linear(576, num_classes)

    def forward(self, x):
        # Extract features
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # shape [B, 576]
        x = self.classifier(x)
        return x
