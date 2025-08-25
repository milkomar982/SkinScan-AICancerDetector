# evaluate_model.py
import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, models
from skin_lesion_data import SkinLesionDataset
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

# ==== Settings ====
MODEL_DIR = "saved_models"
MODEL_PATH = os.path.join(MODEL_DIR, "efficientnet_b0_best.pth")
LABELS_PATH = os.path.join(MODEL_DIR, "label_map.json")
METADATA_PATH = r"C:\Users\milko\Downloads\HAM10000images\HAM10000_metadata.csv"
IMAGES_DIRS = [
    r"C:\Users\milko\Downloads\HAM10000images\HAM10000_images_part_1",
    r"C:\Users\milko\Downloads\HAM10000images\HAM10000_images_part_2"
]

def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load label map
    with open(LABELS_PATH) as f:
        idx_to_label = json.load(f)
    labels = [idx_to_label[str(i)] for i in range(len(idx_to_label))]
    num_classes = len(labels)

    # Load metadata
    df = pd.read_csv(METADATA_PATH)
    LABEL_TO_IDX = {cls: i for i, cls in enumerate(labels)}
    df = df[df['dx'].isin(labels)].copy()
    df['label'] = df['dx'].map(LABEL_TO_IDX)

    # Train/val split
    _, val_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

    # Transforms (same as training)
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # Dataset & loader
    val_ds = SkinLesionDataset(val_df, IMAGES_DIRS, transform=val_transform)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)  # 👈 num_workers=0 for Windows

    # Load model
    model = models.efficientnet_b0(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    # Evaluate
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels_batch in val_loader:
            images, labels_batch = images.to(device), labels_batch.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels_batch.cpu().numpy())

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)

    print(f"Validation Accuracy: {acc*100:.2f}%")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()