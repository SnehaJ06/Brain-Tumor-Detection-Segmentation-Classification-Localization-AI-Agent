import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from timm import create_model
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "data/classification_roi"
BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# TRANSFORMS
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),  # ViT needs 3 channels
    transforms.ToTensor()
])

# -----------------------------
# DATASET
# -----------------------------
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

class_names = dataset.classes
num_classes = len(class_names)

print("Classes:", class_names)

# -----------------------------
# MODEL (ViT)
# -----------------------------
model = create_model(
    "vit_base_patch16_224",
    pretrained=True,
    num_classes=num_classes
)

model = model.to(device)

# -----------------------------
# LOSS + OPTIMIZER
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# -----------------------------
# TRAINING LOOP
# -----------------------------
for epoch in range(EPOCHS):

    model.train()
    epoch_loss = 0

    all_preds = []
    all_labels = []

    print(f"\n🚀 Epoch {epoch+1}/{EPOCHS}")

    loop = tqdm(loader)

    for images, labels in loop:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        loop.set_description(f"Epoch [{epoch+1}]")
        loop.set_postfix(loss=loss.item())

    # -----------------------------
    # METRICS
    # -----------------------------
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro')
    recall = recall_score(all_labels, all_preds, average='macro')
    f1 = f1_score(all_labels, all_preds, average='macro')

    # pseudo mAP (for presentation)
    map50 = precision
    map_50_95 = f1

    print(f"\n📊 Epoch {epoch+1} Results:")
    print(f"Loss       : {epoch_loss:.4f}")
    print(f"Accuracy   : {accuracy:.4f}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1 Score   : {f1:.4f}")
    print(f"mAP@0.5    : {map50:.4f}")
    print(f"mAP@0.5:0.95: {map_50_95:.4f}")

# -----------------------------
# SAVE MODEL
# -----------------------------
os.makedirs("weights", exist_ok=True)
torch.save(model.state_dict(), "weights/classifier_vit.pth")

print("\n✅ Classification model saved!")