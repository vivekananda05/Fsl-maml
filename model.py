import torch
import torch.nn as nn
from torchvision import models

class MetaMobileNet(nn.Module):
    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()

        #  Load pretrained MobileNetV3-Large backbone
        if pretrained:
            backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            backbone = models.mobilenet_v3_small(weights=None)

        # Keep only the feature extractor (convolutional blocks)
        self.features = backbone.features  

        # Final feature output size
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Define a custom classifier
        self.classifier = nn.Linear(576, num_classes)


    def forward(self, x):
        # Forward through frozen feature extractor
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  
        x = self.classifier(x)
        return x
