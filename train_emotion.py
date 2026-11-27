import argparse
import os
import time
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # Permite salvarea graficelor fără fereastră interactivă
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

import config
from models import EmotionResNet

RESULTS_DIR = os.path.join(config.BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =============================================================================
# 1. Transformări & Augmentări (conform Secțiunii 5.1)
# =============================================================================
def get_transforms():
    train_transform = transforms.Compose(
        [
            transforms.Resize((config.EMOTION_IMG_SIZE, config.EMOTION_IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((config.EMOTION_IMG_SIZE, config.EMOTION_IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


# =============================================================================
# 2. Încărcare Dataset (CSV FER-2013, Foldere de imagini sau Smoke Test)
# =============================================================================
class FER2013CSVDataset(Dataset):
    """Încarcă formatul clasic fer2013.csv (coloane: emotion, pixels, Usage)."""

    def __init__(self, csv_path, usage, transform=None):
        df = pd.read_csv(csv_path)
        self.data = df[df["Usage"] == usage].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        label = int(row["emotion"])
        pixels = np.fromstring(row["pixels"], dtype=np.uint8, sep=" ").reshape(48, 48)
        # Convertim din grayscale 48x48 în RGB (3 canale) pentru ResNet
        img = Image.fromarray(pixels).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class MappedImageFolder(Dataset):
    """
    Încarcă foldere cu imagini (ex. angry/, happy/, ...) și mapează etichetele
    exact în ordinea din config.EMOTION_LABELS.
    """

    def __init__(self, root_dir, transform=None):
        self.base_ds = datasets.ImageFolder(root=root_dir)
        self.transform = transform
        target_map = {name.lower(): idx for idx, name in enumerate(config.EMOTION_LABELS)}

        self.samples = []
        for path, orig_idx in self.base_ds.samples:
            class_name = self.base_ds.classes[orig_idx].lower()
            if class_name in target_map:
                self.samples.append((path, target_map[class_name]))

        if not self.samples:
            raise ValueError(
                f"Nu s-au găsit subfoldere cu emoțiile {config.EMOTION_LABELS} în {root_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class SyntheticSmokeDataset(Dataset):
    """Dataset mic sintetic pentru verificarea rapidă a pipeline-ului pe CPU."""

    def __init__(self, num_samples=28, transform=None):
        self.num_samples = num_samples
        self.transform = transform
        rng = np.random.default_rng(42)
        self.images = rng.integers(0, 256, size=(num_samples, 48, 48, 3), dtype=np.uint8)
        self.labels = [i % len(config.EMOTION_LABELS) for i in range(num_samples)]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def build_dataloaders(data_path, batch_size, smoke_test=False):
    train_tf, eval_tf = get_transforms()
    num_workers = 0 if os.name == "nt" else 2
    pin_memory = config.DEVICE.type == "cuda"

    if smoke_test:
        print("[MOD SMOKE-TEST] Se folosesc date sintetice pentru verificarea rapidă.")
        train_ds = SyntheticSmokeDataset(num_samples=28, transform=train_tf)
        val_ds = SyntheticSmokeDataset(num_samples=14, transform=eval_tf)
        test_ds = SyntheticSmokeDataset(num_samples=14, transform=eval_tf)
    elif os.path.isfile(data_path) and data_path.lower().endswith(".csv"):
        print(f"Încărcare FER-2013 din CSV: {data_path}")
        train_ds = FER2013CSVDataset(data_path, usage="Training", transform=train_tf)
        val_ds = FER2013CSVDataset(data_path, usage="PublicTest", transform=eval_tf)
        test_ds = FER2013CSVDataset(data_path, usage="PrivateTest", transform=eval_tf)
    elif os.path.isdir(data_path):
        print(f"Încărcare imagini din foldere: {data_path}")
        train_dir = os.path.join(data_path, "train")
        val_dir = os.path.join(data_path, "val")
        test_dir = os.path.join(data_path, "test")

        if os.path.isdir(train_dir) and os.path.isdir(val_dir):
            train_ds = MappedImageFolder(train_dir, transform=train_tf)
            val_ds = MappedImageFolder(val_dir, transform=eval_tf)
            test_ds = MappedImageFolder(test_dir, transform=eval_tf) if os.path.isdir(test_dir) else val_ds
        elif os.path.isdir(train_dir) and os.path.isdir(test_dir):
            # Dacă avem doar train/ și test/, împărțim train/ în 85% train + 15% val
            full_train_aug = MappedImageFolder(train_dir, transform=train_tf)
            full_train_eval = MappedImageFolder(train_dir, transform=eval_tf)
            n_total = len(full_train_aug)
            indices = np.random.default_rng(42).permutation(n_total)
            split = int(0.85 * n_total)
            train_ds = Subset(full_train_aug, indices[:split])
            val_ds = Subset(full_train_eval, indices[split:])
            test_ds = MappedImageFolder(test_dir, transform=eval_tf)
        else:
            raise FileNotFoundError(
                f"Folderul {data_path} trebuie să conțină subfolderele 'train/' și 'test/' (sau 'val/')."
            )
    else:
        raise FileNotFoundError(f"Calea specificată nu există: {data_path}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    print(f"Dimensiuni seturi -> Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return train_loader, val_loader, test_loader


# =============================================================================
# 3. Bucla de antrenare și evaluare
# =============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, np.array(all_labels), np.array(all_preds)



def save_training_curves(history_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title("Cross-Entropy Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["train_acc"] * 100, label="Train Acc (%)", marker="o")
    axes[1].plot(history_df["epoch"], history_df["val_acc"] * 100, label="Val Acc (%)", marker="s")
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_confusion_matrix(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(config.EMOTION_LABELS))))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(config.EMOTION_LABELS)),
        yticks=np.arange(len(config.EMOTION_LABELS)),
        xticklabels=config.EMOTION_LABELS,
        yticklabels=config.EMOTION_LABELS,
        ylabel="True Emotion",
        xlabel="Predicted Emotion",
        title="Confusion Matrix - Facial Expression Recognition",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()



def main():
    parser = argparse.ArgumentParser(description="Antrenare EmotionResNet pe FER-2013 / CK+")
    parser.add_argument("--data", type=str, default="datasets/fer2013", help="Calea către fer2013.csv sau folderul dataset-ului")
    parser.add_argument("--epochs", type=int, default=20, help="Numărul de epoci")
    parser.add_argument("--batch-size", type=int, default=64, help="Dimensiunea batch-ului")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate pentru AdamW")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay pentru AdamW")
    parser.add_argument("--smoke-test", action="store_true", help="Rulează un test rapid pe date sintetice (nu suprascrie modelul real)")
    args = parser.parse_args()

    print(f"Device utilizat: {config.DEVICE}")
    if args.smoke_test:
        args.epochs = 2
        args.batch_size = 8
        weights_out = os.path.join(config.WEIGHTS_DIR, "smoke_test_emotion.pth")
    else:
        weights_out = config.EMOTION_WEIGHTS_PATH

    train_loader, val_loader, test_loader = build_dataloaders(
        args.data, args.batch_size, smoke_test=args.smoke_test
    )

    model = EmotionResNet(pretrained=True).to(config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = -1.0
    history = []

    print("\n--- Începere antrenare ---")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, config.DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, config.DEVICE)
        scheduler.step()
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        saved_msg = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), weights_out)
            saved_msg = " -> [SALVAT BEST .pth]"

        print(
            f"Epoca {epoch:02d}/{args.epochs} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%{saved_msg}"
        )

    history_df = pd.DataFrame(history)
    history_csv = os.path.join(RESULTS_DIR, "training_history.csv")
    curves_png = os.path.join(RESULTS_DIR, "training_curves.png")
    cm_png = os.path.join(RESULTS_DIR, "confusion_matrix.png")

    history_df.to_csv(history_csv, index=False)
    save_training_curves(history_df, curves_png)

    print("\n--- Evaluare finală pe setul de Test ---")
    model.load_state_dict(torch.load(weights_out, map_location=config.DEVICE, weights_only=True))
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, config.DEVICE)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print(f"Test Loss:      {test_loss:.4f}")
    print(f"Test Accuracy:  {test_acc*100:.2f}%")
    print(f"Precision (w):  {precision*100:.2f}%")
    print(f"Recall (w):     {recall*100:.2f}%")
    print(f"F1-Score (w):   {f1*100:.2f}%\n")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(config.EMOTION_LABELS))),
            target_names=config.EMOTION_LABELS,
            zero_division=0,
        )
    )

    save_confusion_matrix(y_true, y_pred, cm_png)
    print(f"Model salvat în:        {weights_out}")
    print(f"Grafice salvate în:     {curves_png}")
    print(f"Matrice confuzie în:    {cm_png}")


if __name__ == "__main__":
    main()