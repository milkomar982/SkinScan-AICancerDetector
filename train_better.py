# train_better.py
import os, json, argparse, time
import pandas as pd
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, models

from skin_lesion_data import SkinLesionDataset  # your existing dataset

# ---------- Args ----------
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata_path", type=str, required=False,
                    default=r"C:\Users\milko\Downloads\HAM10000images\HAM10000_metadata.csv")
    ap.add_argument("--images_dir_1", type=str, required=False,
                    default=r"C:\Users\milko\Downloads\HAM10000images\HAM10000_images_part_1")
    ap.add_argument("--images_dir_2", type=str, required=False,
                    default=r"C:\Users\milko\Downloads\HAM10000images\HAM10000_images_part_2")
    ap.add_argument("--model", type=str, choices=["resnet18","resnet50","efficientnet_b0"],
                    default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=4, help="early-stop patience (epochs)")
    ap.add_argument("--save_dir", type=str, default="saved_models")
    ap.add_argument("--num_workers", type=int, default=2)
    return ap.parse_args()

# ---------- Fixed label order (matches your app.py) ----------
FIXED_LABELS = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
LABEL_TO_IDX = {cls: i for i, cls in enumerate(FIXED_LABELS)}

def main():
    args = get_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ----- Load metadata -----
    df = pd.read_csv(args.metadata_path)
    # Keep only classes we expect (HAM10000 already fits)
    df = df[df['dx'].isin(FIXED_LABELS)].copy()

    # Map to fixed indices (prevents label-order drift)
    df['label'] = df['dx'].map(LABEL_TO_IDX)

    # ----- Train/Val split (stratified) -----
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df['label'],
        random_state=42
    )

    # ----- Transforms (strong aug on train) -----
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    images_dirs = [args.images_dir_1, args.images_dir_2]
    train_ds = SkinLesionDataset(train_df, images_dirs, transform=train_transform)
    val_ds   = SkinLesionDataset(val_df,   images_dirs, transform=val_transform)

    # ----- Class imbalance handling with WeightedRandomSampler -----
    class_counts = Counter(train_df['label'].values.tolist())
    inv_freq = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = train_df['label'].map(lambda x: inv_freq[x]).values
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # ----- Model -----
    num_classes = len(FIXED_LABELS)

    if args.model == "resnet18":
        model = _get_resnet(18, num_classes)
    elif args.model == "resnet50":
        model = _get_resnet(50, num_classes)
    else:  # efficientnet_b0
        model = _get_efficientnet_b0(num_classes)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_path = os.path.join(args.save_dir, f"{args.model}_best.pth")
    epochs_no_improve = 0

    # Save the label map JSON once (used by the app)
    label_map_path = os.path.join(args.save_dir, "label_map.json")
    with open(label_map_path, "w") as f:
        json.dump({str(i): cls for i, cls in enumerate(FIXED_LABELS)}, f, indent=2)
    print(f"Saved label map to {label_map_path}")

    # Save model info (architecture)
    info_path = os.path.join(args.save_dir, "model_info.json")
    with open(info_path, "w") as f:
        json.dump({"arch": args.model}, f, indent=2)
    print(f"Saved model info to {info_path}")

    print(f"Class counts (train): {class_counts}")
    print("Starting training...")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)

        dt = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} | "
              f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.2f}% | {dt:.1f}s")

        # Save per-epoch checkpoint
        epoch_path = os.path.join(args.save_dir, f"{args.model}_epoch{epoch}.pth")
        torch.save(model.state_dict(), epoch_path)

        # Early stopping on best val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ New best saved → {best_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print("Early stopping triggered.")
                break

    print("Training complete.")
    print(f"Best checkpoint: {best_path}")

# ---------- Helpers ----------
def _train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running += loss.item()
    return running / max(1, len(loader))

@torch.no_grad()
def _evaluate(model, loader, criterion, device):
    model.eval()
    total, correct, running = 0, 0, 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running += loss.item()
        preds = outputs.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
    val_loss = running / max(1, len(loader))
    val_acc = 100.0 * correct / max(1, total)
    return val_loss, val_acc

def _get_resnet(depth, num_classes):
    # Use new weights API if available; fallback to pretrained=True for older torchvision
    if depth == 18:
        try:
            weights = models.ResNet18_Weights.DEFAULT
            m = models.resnet18(weights=weights)
        except Exception:
            m = models.resnet18(pretrained=True)
        in_feats = m.fc.in_features
        m.fc = nn.Linear(in_feats, num_classes)
        return m
    elif depth == 50:
        try:
            weights = models.ResNet50_Weights.DEFAULT
            m = models.resnet50(weights=weights)
        except Exception:
            m = models.resnet50(pretrained=True)
        in_feats = m.fc.in_features
        m.fc = nn.Linear(in_feats, num_classes)
        return m
    else:
        raise ValueError("Unsupported ResNet depth")

def _get_efficientnet_b0(num_classes):
    try:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        m = models.efficientnet_b0(weights=weights)
    except Exception:
        m = models.efficientnet_b0(pretrained=True)
    in_feats = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_feats, num_classes)
    return m

if __name__ == "__main__":
    main()