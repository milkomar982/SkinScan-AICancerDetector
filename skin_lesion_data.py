from torch.utils.data import Dataset
from PIL import Image
import os

class SkinLesionDataset(Dataset):
    def __init__(self, df, images_dirs, transform=None):
        self.df = df
        self.images_dirs = images_dirs if isinstance(images_dirs, list) else [images_dirs]
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]['image_id'] + '.jpg'
        
        # Try each folder until found
        img_path = None
        for d in self.images_dirs:
            possible_path = os.path.join(d, img_name)
            if os.path.exists(possible_path):
                img_path = possible_path
                break
        
        if img_path is None:
            raise FileNotFoundError(f"Image {img_name} not found in any provided directories.")
        
        image = Image.open(img_path).convert('RGB')
        label = self.df.iloc[idx]['label']

        if self.transform:
            image = self.transform(image)

        return image, label