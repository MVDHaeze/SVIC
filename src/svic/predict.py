import torch
from torch.utils.data import DataLoader, Subset

from svic.preprocessing import (
    CLASSES,
    TwoFolderDataset,
    get_device,
    get_split_indices,
    load_model,
    val_tf,
)
from svic.constants import DATA_INT_DIR

device = get_device()
model = load_model(device)

_, val_idx = get_split_indices()
val_ds = Subset(TwoFolderDataset(DATA_INT_DIR, transform=val_tf), val_idx)
loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)

# confusion[true][pred]
confusion = [[0, 0], [0, 0]]
with torch.no_grad():
    for x, y in loader:
        preds = (model(x.to(device)) > 0).long().cpu()
        for t, p in zip(y.tolist(), preds.tolist()):
            confusion[t][p] += 1

total = sum(map(sum, confusion))
correct = confusion[0][0] + confusion[1][1]
print(f"Validation images: {total} | Accuracy: {correct / total:.3f}\n")
print(f"{'':>18}" + "".join(f"pred {c:>16}" for c in CLASSES))
for i, c in enumerate(CLASSES):
    print(f"true {c:>13}" + "".join(f"{confusion[i][j]:>21}" for j in range(2)))

for i, c in enumerate(CLASSES):
    tp = confusion[i][i]
    recall = tp / max(sum(confusion[i]), 1)
    precision = tp / max(confusion[0][i] + confusion[1][i], 1)
    print(f"\n{c}: precision {precision:.3f} | recall {recall:.3f}")
