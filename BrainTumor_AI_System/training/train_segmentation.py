import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from models.unet_model import UNet
import torch.nn as nn
import torch.optim as optim

IMG_DIR = "data/segmentation_png/images"
MASK_DIR = "data/segmentation_png/masks"

# Device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Dataset Class
# -----------------------------
class TumorDataset(Dataset):
    def __init__(self):
        self.images = os.listdir(IMG_DIR)

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(IMG_DIR, self.images[idx])
        mask_path = os.path.join(MASK_DIR, self.images[idx])

        img = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        img = self.transform(img)
        mask = self.transform(mask)

        # Convert mask to binary (IMPORTANT)
        mask = (mask > 0.5).float()

        return img, mask


# -----------------------------
# DataLoader
# -----------------------------
dataset = TumorDataset()
loader = DataLoader(dataset, batch_size=8, shuffle=True)


# -----------------------------
# Model
# -----------------------------
model = UNet().to(device)

# Correct loss
criterion = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(model.parameters(), lr=1e-4)


# -----------------------------
# Training Loop
# -----------------------------
for epoch in range(10):
    model.train()
    loss_epoch = 0

    for img, mask in loader:
        img = img.to(device)
        mask = mask.to(device)

        pred = model(img)
        loss = criterion(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_epoch += loss.item()

    print(f"Epoch {epoch+1} Loss: {loss_epoch:.4f}")


# -----------------------------
# Save Model
# -----------------------------
os.makedirs("weights", exist_ok=True)
torch.save(model.state_dict(), "weights/unet_segmenter.pth")

print("✅ Segmentation model saved")