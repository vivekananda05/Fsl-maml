import torch.nn as nn
from torchvision import models

class MetaMobileNet(nn.Module):
    def __init__(self, num_classes=10, pretrained=False):
        super().__init__()
        mobilenet = models.mobilenet_v2(pretrained=pretrained)
        feature_dim = mobilenet.classifier[-1].in_features
        mobilenet.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, num_classes)
        )
        self.net = mobilenet

    def forward(self, x):
        return self.net(x)
