import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from svic.utils.helpers import TwoFolderDataset, get_device, get_split_indices
from svic.data import train_transformed, val_transformed
from svic.models.cnn import SimpleCNN
from svic.constants import *
from svic.models.resnet import ResNetBinClass

torch.manual_seed(SEED)
device = get_device()

train_full = TwoFolderDataset(DATA_INT_DIR, transform=train_transformed)
val_full = TwoFolderDataset(DATA_INT_DIR, transform=val_transformed)
train_idx, val_idx = get_split_indices()

train_loader = DataLoader(
    Subset(train_full, train_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=2
)
val_loader = DataLoader(
    Subset(val_full, val_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=2
)

model = ResNetBinClass().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)


def run_epoch(loader, train):
    model.train(train)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.float().to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += ((logits > 0).float() == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


if __name__ == "__main__":
    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(train_loader, train=True)
        va_loss, va_acc = run_epoch(val_loader, train=False)
        scheduler.step(va_loss)
        print(
            f"Epoch [{epoch}/{MAX_EPOCHS}]  "
            f"Train loss {tr_loss:.4f} accuracy {tr_acc:.3f}  |  "
            f"Val loss {va_loss:.4f} accuracy {va_acc:.3f}"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print("  Best model saved (improved validation loss).")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print("Early stopping triggered (no improvement).")
                break

    print("\nTraining complete. Loading best model for final checks.")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    final_loss, final_acc = run_epoch(val_loader, train=False)
    print(
        f"Final validation (best model): loss {final_loss:.4f} | accuracy {final_acc:.3f}"
    )
