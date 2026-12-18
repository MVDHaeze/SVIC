import argparse
from pathlib import Path
import torch
from PIL import Image
from svic.utils.helpers import get_device
from svic.data import val_transform
from svic.models.resnet import load_model
from svic.constants import IMG_EXT

parser = argparse.ArgumentParser(
    description="Seefood Ripoff: Binary Classifier for hot dogs"
)
parser.add_argument("path", type=Path, help="an image file or a folder of images")
args = parser.parse_args()

device = get_device()
model = load_model(device)

if args.path.is_dir():
    files = sorted(f for f in args.path.rglob("*") if f.suffix.lower() in IMG_EXT)
else:
    files = [args.path]

if not files:
    raise FileNotFoundError(f"No images found at {args.path}")

with torch.no_grad():
    for f in files:
        img = val_transform(Image.open(f).convert("RGB")).unsqueeze(0).to(device)
        prob_other = torch.sigmoid(model(img)).item()
        label = "other" if prob_other > 0.5 else "hot dog"
        confidence = prob_other if prob_other > 0.5 else 1 - prob_other
        print(f"{f.name}: {label} ({confidence:.1%})")
