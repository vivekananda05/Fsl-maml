# import torch.nn as nn
# from torchvision import models

# class MetaMobileNet(nn.Module):
#     def __init__(self, num_classes=10, weights=None):
#         super().__init__()
#         mobilenet = models.mobilenet_v2(weights=None)
#         feature_dim = mobilenet.classifier[-1].in_features
#         mobilenet.classifier = nn.Sequential(
#             nn.Dropout(0.2),
#             nn.Linear(feature_dim, num_classes)
#         )
#         self.net = mobilenet

#     # def forward(self, x):
#     #     return self.net(x)
#     def forward(self, x):
#         # Pass through feature extractor
#         feats = self.net.features(x)
#         # Global average pooling
#         feats = feats.mean([2, 3])  # shape [B, 576]
#         # Pass through custom classifier
#         out = self.classifier(feats)
#         return out

# model.py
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
