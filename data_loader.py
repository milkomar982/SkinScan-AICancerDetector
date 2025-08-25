import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class SkinCancerDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Get image ID and label (dx)
        image_id = self.data.iloc[idx]['image_id']
        label = self.data.iloc[idx]['dx']

        # Try to find the image in either folder
        img_path = None
        for folder in self.image_dirs:
            potential_path = os.path.join(folder, image_id + '.jpg')
            if os.path.exists(potential_path):
                img_path = potential_path
                break

        if img_path is None:
            raise FileNotFoundError(f"Image {image_id}.jpg not found in any folder")

        image = Image.open(img_path).convert('RGB')

        # Apply transformations if any
        if self.transform:
            image = self.transform(image)

        return image, label

# Define transforms (resize, to tensor, normalize)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225])
])

# Example usage:
if __name__ == "__main__":
    dataset = SkinCancerDataset(
        csv_file='"C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_metadata.csv"',
        image_dir=['C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_1', 'C:\\Users\\milko\\Downloads\\HAM10000images\\HAM10000_images_part_2'],
        transform=transform
    )

    # Test first image loading
    img, label = dataset[0]
    print(f"Image shape: {img.shape}, Label: {label}")