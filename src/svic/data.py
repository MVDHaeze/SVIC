import random
from torchvision import transforms
from svic.constants import *
import os

rng_unif = random.uniform(0, 1)
rng_deg = random.randint(0, 360)

# For ease of use, train with ImageNet pretrained normalization for RGB
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_transformed = transforms.Compose(
    [
        transforms.RandomResizedCrop(IMG_INTPUT_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(rng_deg),
        transforms.ColorJitter(rng_unif, rng_unif, rng_unif),
        transforms.ToTensor(),
        norm,
    ]
)
val_transformed = transforms.Compose(
    [
        transforms.Resize((IMG_INTPUT_SIZE, IMG_INTPUT_SIZE)),
        transforms.ToTensor(),
        norm,
    ]
)
