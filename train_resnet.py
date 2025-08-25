# train_resnet.py

import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from skin_lesion_data import SkinLesionDataset  # your custom Dataset class

# ==== 1. Paths ====
metadata_path = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_metadata.csv"
images_dir_1 = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_1"
images_dir_2 = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_2"
images_dirs = [images_dir_1, images_dir_2]

# ==== 2. Load metadata ====
df = pd.read_csv(metadata_path)

# ==== 3. Map lesion types to numeric labels ====
lesion_types = df['dx'].unique()
label_map = {label: idx for idx, label in enumerate(lesion_types)}
df['label'] = df['dx'].map(label_map)
num_classes = len(label_map)

# ==== 4. Train/test split ====
from sklearn.model_selection import train_test_split
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df['label'],
    random_state=42
)

# ==== 5. Transforms ====
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ==== 6. Create datasets and dataloaders ====
train_dataset = SkinLesionDataset(train_df, images_dirs, transform=train_transform)
test_dataset  = SkinLesionDataset(test_df, images_dirs, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ==== 7. Device and model ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ==== 8. Training loop ====
def train(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Train Loss: {running_loss / len(loader):.4f}")

# ==== 9. Testing loop ====
def test(model, loader):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Test Accuracy: {100 * correct / total:.2f}%")

# ==== 10. Run training with saving per epoch and best model tracking ====
save_dir = "saved_models"
os.makedirs(save_dir, exist_ok=True)
best_acc = 0.0

num_epochs = 3  # start small
for epoch in range(num_epochs):
    print(f"Epoch {epoch+1}/{num_epochs}")
    train(model, train_loader, criterion, optimizer)
    
    # Compute test accuracy
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    print(f"Test Accuracy: {acc:.2f}%")

    # Save model for this epoch
    epoch_path = os.path.join(save_dir, f"resnet18_epoch{epoch+1}.pth")
    torch.save(model.state_dict(), epoch_path)
    print(f"Model saved for epoch {epoch+1} at {epoch_path}")

    # Save best model
    if acc > best_acc:
        best_acc = acc
        best_path = os.path.join(save_dir, "resnet18_best.pth")
        torch.save(model.state_dict(), best_path)
        print(f"New best model saved at {best_path}")

print("Training complete.")