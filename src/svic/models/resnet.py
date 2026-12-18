from torchvision import models
import torch.nn as nn
import torch
from svic.constants import *
import os


class ResNetBinClass(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = models.resnet18(weights="DEFAULT")
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x):
        return self.net(x).squeeze(1)


def load_model(device):
    model = ResNetBinClass(pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model
