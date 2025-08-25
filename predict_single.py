# predict_single.py
import torch
from torchvision import models, transforms
from PIL import Image

# ==== 1. Paths & device ====
image_path = "C:\\Users\\milko\\Downloads\\shutterstock-2153145295-689487.webp"  # replace with your image
model_path = "saved_models/resnet18_best.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==== 2. Label mapping ====
label_map = {
    0: "akiec",
    1: "bcc",
    2: "bkl",
    3: "df",
    4: "mel",
    5: "nv",
    6: "vasc"
}
# If you have a different mapping from training, adjust accordingly

# ==== 3. Load image and preprocess ====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

image = Image.open(image_path).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(device)  # add batch dim

# ==== 4. Load model ====
model = models.resnet18(weights=None)  # don't download pretrained, we'll load our trained weights
num_classes = len(label_map)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ==== 5. Predict ====
with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]  # get probs for first (and only) sample

# ==== 6. Display confidence scores ====
for idx, prob in enumerate(probabilities):
    print(f"{label_map[idx]}: {prob.item():.4f}")

# ==== 7. Top prediction ====
pred_idx = torch.argmax(probabilities).item()
print(f"\nPredicted lesion type: {label_map[pred_idx]} ({probabilities[pred_idx]:.4f} confidence)")