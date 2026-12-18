import torch
from torch.utils.data import DataLoader, Subset
from svic.utils.helpers import TwoFolderDataset, get_device, get_split_indices
from svic.constants import *
from svic.models.resnet import load_model
from svic.data import val_transform
import shutil
from pathlib import Path

device = get_device()
model = load_model(device)

_, val_idx = get_split_indices()
val_ds = Subset(TwoFolderDataset(DATA_INT_DIR, transform=val_transform), val_idx)
loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)

if __name__ == "__main__":
    confusion_matrix = [[0, 0], [0, 0]]
    base = TwoFolderDataset(DATA_INT_DIR)
    val_paths = [base.samples[i][0] for i in val_idx]
    probs, labels = [], []

    with torch.no_grad():
        for x, y in loader:
            preds = (model(x.to(device)) > 0).long().cpu()
            probs += torch.sigmoid(model(x.to(device))).cpu().tolist()
            labels += y.tolist()
            for t, p in zip(y.tolist(), preds.tolist()):
                confusion_matrix[t][p] += 1

    total = sum(map(sum, confusion_matrix))
    correct = confusion_matrix[0][0] + confusion_matrix[1][1]
    print(f"Validation images: {total} | Accuracy: {correct / total:.3f}\n")
    print(f"{'':>18}" + "".join(f"pred {c:>16}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(
            f"true {c:>13}" + "".join(f"{confusion_matrix[i][j]:>21}" for j in range(2))
        )

    for i, c in enumerate(CLASSES):
        tp = confusion_matrix[i][i]
        recall = tp / max(sum(confusion_matrix[i]), 1)
        precision = tp / max(confusion_matrix[0][i] + confusion_matrix[1][i], 1)
        print(f"\n{c}: precision {precision:.3f} | recall {recall:.3f}")

    for path, p, t in zip(val_paths, probs, labels):
        if (p > 0.5) != bool(t):
            kind = "missed_hot_dog" if t == 0 else "false_hot_dog"
            out = MISCLASS_DIR / kind
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                path, out / f"{p:.2f}_{Path(path).parent.name}_{Path(path).name}"
            )

    print("\nthreshold (P not-hot-dog)  precision  recall")
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        tp = sum(1 for p, t in zip(probs, labels) if t == 0 and p <= thr)
        fp = sum(1 for p, t in zip(probs, labels) if t == 1 and p <= thr)
        fn = sum(1 for p, t in zip(probs, labels) if t == 0 and p > thr)
        print(f"{thr:>25}  {tp / max(tp + fp, 1):.3f}      {tp / max(tp + fn, 1):.3f}")
