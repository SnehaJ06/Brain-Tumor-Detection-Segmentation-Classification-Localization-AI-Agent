import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from efficientnet_pytorch import EfficientNet

# -----------------------
# CONFIGURATION
# -----------------------
DATA_DIR = "test_data/Training"
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-4
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_PATH = "weights/detector.pth"

# -----------------------
# TRANSFORMS
# -----------------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# -----------------------
# DATASETS
# -----------------------
dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)

# Train / Validation split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# -----------------------
# MODEL
# -----------------------
model = EfficientNet.from_pretrained("efficientnet-b3")
model._fc = nn.Linear(model._fc.in_features, 2)
model = model.to(DEVICE)

# -----------------------
# LOSS & OPTIMIZER
# -----------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# -----------------------
# TRAINING LOOP
# -----------------------
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # -----------------------
    # VALIDATION
    # -----------------------
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {train_loss:.4f} | Val Acc: {acc:.2f}%")

# -----------------------
# SAVE MODEL
# -----------------------
os.makedirs("weights", exist_ok=True)
torch.save(model.state_dict(), SAVE_PATH)

print(f"\n✅ Detection model saved at: {SAVE_PATH}")
