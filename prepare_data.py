import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision import transforms
from torch.utils.data import DataLoader

# Load metadata
metadata_path = "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_metadata.csv"
df = pd.read_csv(metadata_path)

# Map lesion types to numeric labels
lesion_types = df['dx'].unique()
label_map = {label: idx for idx, label in enumerate(lesion_types)}
df['label'] = df['dx'].map(label_map)

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Split dataset
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# Import your custom dataset class
from skin_lesion_data import SkinLesionDataset  # <-- filename where you saved it

# Paths to your two image folders
image_dirs = [
    "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_1",
    "C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_2"
]

# Create dataset objects
train_dataset = SkinLesionDataset(train_df, image_dirs, transform=transform)
test_dataset = SkinLesionDataset(test_df, image_dirs, transform=transform)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"Train size: {len(train_dataset)}, Test size: {len(test_dataset)}")