# predict_xray.py

import sys
import os
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

# -----------------------------
# 0. Config
# -----------------------------
MODEL_PATH = "model_saved.pth"   # RELATIVE PATH (important)
IMG_SIZE = 224                   # MUST match training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 1. Model (same as training)
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 56 * 56, 64),
            nn.ReLU(),
            nn.Linear(64, 2)   # NORMAL / PNEUMONIA
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# -----------------------------
# 2. Image preprocessing
# -----------------------------
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.5, 0.5, 0.5])
    ])

    image = transform(image)
    image = image.unsqueeze(0)  # (1, 3, 224, 224)
    return image

# -----------------------------
# 3. Prediction function
# -----------------------------
def predict(image_path):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run training first."
        )

    model = SimpleCNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    image = load_image(image_path).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy().flatten()

    classes = ["NORMAL", "PNEUMONIA"]
    pred_index = probabilities.argmax()
    pred_label = classes[pred_index]
    confidence = probabilities[pred_index]

    return pred_label, confidence, probabilities

# -----------------------------
# 4. Main
# -----------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_xray.py <xray_image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print("Image not found:", image_path)
        sys.exit(1)

    label, confidence, probs = predict(image_path)

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Probabilities -> NORMAL: {probs[0]:.3f}, PNEUMONIA: {probs[1]:.3f}")
