import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from timm import create_model

# ===============================
# CONFIG
# ===============================
DATA_DIR = "data/classification_figshare"
BATCH_SIZE = 16
EPOCHS = 15
LR = 3e-4
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_PATH = "weights/classifier.pth"

# ===============================
# TRANSFORMS
# ===============================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

# ===============================
# DATASET
# ===============================
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

class_names = dataset.classes
print("Classes:", class_names)

# 80% train / 20% val split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# ===============================
# MODEL
# ===============================
model = create_model(
    "vit_base_patch16_224",
    pretrained=True,
    num_classes=3
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)

# ===============================
# TRAINING LOOP
# ===============================
best_acc = 0

for epoch in range(EPOCHS):

    # ---- TRAIN ----
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # ---- VALIDATION ----
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total * 100

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Loss: {running_loss:.4f} "
          f"Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        os.makedirs("weights", exist_ok=True)
        torch.save(model.state_dict(), SAVE_PATH)

print(f"\n✅ Classification model saved at: {SAVE_PATH}")
print(f"Best Validation Accuracy: {best_acc:.2f}%")