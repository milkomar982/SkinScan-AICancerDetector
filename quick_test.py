import torch
import torch.nn as nn
from torchvision import models

MODEL_PATH = "saved_models/best_model.pth"

# Load model
model = models.efficientnet_b0(pretrained=False)
num_ftrs = model.classifier[1].in_features
# Just assume 2 classes for now (adjust if needed)
model.classifier[1] = nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Create fake input (batch of 1 image, 3x224x224)
dummy_input = torch.randn(1, 3, 224, 224)

# Run forward pass
with torch.no_grad():
    outputs = model(dummy_input)
    print("Output shape:", outputs.shape)
    print("Raw logits:", outputs)