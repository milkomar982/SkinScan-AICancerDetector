import os
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import transforms
from skin_lesion_data import SkinLesionDataset  # import your Dataset class

# ==== 1. Paths ====
metadata_path = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_metadata.csv"
images_dir_1 = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_1"
images_dir_2 = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_2"

# ==== 2. Load metadata ====
df = pd.read_csv(metadata_path)

# ==== 3. Map lesion types to labels ====
lesion_types = df['dx'].unique()
label_map = {label: idx for idx, label in enumerate(lesion_types)}
df['label'] = df['dx'].map(label_map)

# ==== 4. Merge image folders ====
# Optional: Just store both paths in a list and check each when loading
images_dir = [images_dir_1, images_dir_2]  # we’ll handle this in Dataset class

# ==== 5. Train/test split ====
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df['label'],
    random_state=42
)

# ==== 6. Transforms ====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ==== 7. Create datasets ====
train_dataset = SkinLesionDataset(train_df, images_dir, transform=transform)
test_dataset = SkinLesionDataset(test_df, images_dir, transform=transform)

# ==== 8. Create dataloaders ====
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

# Quick test: grab one batch
# ----------------------------
images, labels = next(iter(train_loader))
print(f"Images shape: {images.shape}")
print(f"Labels: {labels}")

# Optional visualization
import matplotlib.pyplot as plt
import numpy as np

img = images[0].numpy().transpose((1, 2, 0))
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
img = std * img + mean  # un-normalize
img = np.clip(img, 0, 1)

# Show with actual lesion name instead of number
inv_label_map = {v: k for k, v in label_map.items()}
plt.imshow(img)
plt.title(f"Label: {inv_label_map[labels[0].item()]}")
plt.show()