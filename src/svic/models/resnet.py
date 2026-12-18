from torchvision import models
import torch.nn as nn


class ResNetBinClass(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = models.resnet18(weights="DEFAULT")
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x).squeeze(1)
