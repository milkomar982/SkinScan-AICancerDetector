#app.py

from flask import Flask, request, jsonify, render_template
from PIL import Image
import io
import torch
from torchvision import transforms, models
import torch.nn.functional as F
import json
import os

app = Flask(__name__)

# ==== 1. Device ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Add this mapping at the top of app.py
label_map = {
    "akiec": "Actinic Keratoses and Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus",
    "vasc": "Vascular Lesion"
}

# ==== 2. Load model metadata (labels + architecture) ====
MODEL_DIR = "saved_models"
MODEL_PATH = os.path.join(MODEL_DIR, "efficientnet_b0_best.pth")
LABELS_PATH = os.path.join(MODEL_DIR, "label_map.json")
INFO_PATH = os.path.join(MODEL_DIR, "model_info.json")

# Load label map
with open(LABELS_PATH) as f:
    idx_to_label = json.load(f)
labels = [idx_to_label[str(i)] for i in range(len(idx_to_label))]

# Load model info
with open(INFO_PATH) as f:
    info = json.load(f)
arch = info.get("arch", "resnet18")
num_classes = len(labels)

# Initialize model
if arch.startswith("resnet"):
    depth = int(arch.replace("resnet", ""))
    model = getattr(models, f"resnet{depth}")(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
elif arch.startswith("efficientnet"):
    model = getattr(models, arch)(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, num_classes)
else:
    raise ValueError(f"Unsupported architecture {arch}")

# Load checkpoint
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# ==== 3. Image transforms ====
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ==== 4. Routes ====
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_single():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        input_tensor = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = F.softmax(outputs[0], dim=0)

        top5_prob, top5_idx = torch.topk(probs, 5)
        results = []
        for i in range(top5_prob.size(0)):
            short_label = labels[top5_idx[i].item()]
            full_label = label_map.get(short_label, short_label)  # use full name if available
            results.append({
                "label": full_label,
                "confidence": float(top5_prob[i].item())
            })

        return render_template("results.html", predictions=results, filename=file.filename)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==== 5. Run server ====
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)