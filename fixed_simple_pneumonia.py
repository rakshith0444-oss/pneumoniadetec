# fixed_simple_pneumonia.py
# More robust/simpler loader for Windows & OneDrive users
# Usage: python fixed_simple_pneumonia.py

import os
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # allow truncated images

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

# --- Config ---
DATA_DIR = r"C:\Users\chinu\OneDrive\Desktop\Pnuemonia\data"  # update if you moved dataset
BATCH_SIZE = 8
IMG_SIZE = 128
EPOCHS = 3
NUM_WORKERS = 0   # use 0 on Windows to avoid worker-related hangs

# --- Robust image loader ---
def pil_loader_safe(path):
    """Open image and convert to RGB. If fails, return a small black image."""
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except Exception as e:
        print(f"WARNING: failed to load image {path}: {e}")
        # return a dummy black RGB image so DataLoader doesn't crash
        return Image.new('RGB', (IMG_SIZE, IMG_SIZE), (0, 0, 0))

# --- transforms ---
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# --- Datasets ---
train_dir = os.path.join(DATA_DIR, 'train')
test_dir  = os.path.join(DATA_DIR, 'test')

if not os.path.isdir(train_dir):
    raise RuntimeError(f"Train dir not found: {train_dir}\nPlease ensure train/test are inside {DATA_DIR}")

print("Counting images in train/test...")
def count_images(folder):
    totals = {}
    for cls in os.listdir(folder):
        cls_path = os.path.join(folder, cls)
        if os.path.isdir(cls_path):
            totals[cls] = len([f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path,f))])
    return totals

print("Train counts:", count_images(train_dir))
print("Test counts:", count_images(test_dir))

train_ds = datasets.ImageFolder(train_dir, transform=transform, loader=pil_loader_safe)
test_ds  = datasets.ImageFolder(test_dir,  transform=transform, loader=pil_loader_safe)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# --- Simple model ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        # compute flattened size for IMG_SIZE
        flat = 32 * (IMG_SIZE // 4) * (IMG_SIZE // 4)
        self.fc = nn.Sequential(
            nn.Linear(flat, 64), nn.ReLU(), nn.Linear(64, 2)
        )
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)
model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# --- Train (very small) ---
for epoch in range(EPOCHS):
    model.train()
    total, correct = 0, 0
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
        loop.set_postfix(loss=loss.item(), acc=100.0*correct/max(total,1))
    print(f"Epoch {epoch+1} finished. Train acc: {100*correct/total:.2f}%")

# --- Simple test pass ---
model.eval()
total, correct = 0, 0
with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
print("Test acc: {:.2f}%".format(100*correct/max(total,1)))

# Save model for later inference
save_path = r"C:\Users\chinu\OneDrive\Desktop\Pnuemonia\model_saved.pth"
torch.save(model.state_dict(), save_path)
print("Saved model to:", save_path)
