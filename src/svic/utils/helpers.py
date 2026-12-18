import torch
from torchvision import datasets
from svic.constants import *
import os


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TwoFolderDataset(datasets.ImageFolder):
    def find_classes(self, directory):
        return CLASSES, {c: i for i, c in enumerate(CLASSES)}


def get_split_indices():
    dataset = TwoFolderDataset(DATA_INT_DIR)
    train_idx, val_idx = [], []
    for c in range(len(CLASSES)):
        idx = [i for i, (_, label) in enumerate(dataset.samples) if label == c]
        RNG.shuffle(idx)
        cut = int(len(idx) * (1 - TRAIN_VAL_SPLIT))
        train_idx += idx[:cut]
        val_idx += idx[cut:]
    return train_idx, val_idx
