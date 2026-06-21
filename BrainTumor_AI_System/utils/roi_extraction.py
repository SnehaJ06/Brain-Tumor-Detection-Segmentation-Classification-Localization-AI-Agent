import os
import torch
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
from models.unet_model import UNet

# -----------------------------
# PATHS
# -----------------------------
INPUT_DIR = "data/classification_figshare"
OUTPUT_DIR = "data/classification_roi"
MODEL_PATH = "weights/unet_segmenter.pth"

# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# LOAD MODEL
# -----------------------------
model = UNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# -----------------------------
# TRANSFORM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# -----------------------------
# CREATE OUTPUT FOLDERS
# -----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# PROCESS EACH CLASS
# -----------------------------
for label in os.listdir(INPUT_DIR):

    input_folder = os.path.join(INPUT_DIR, label)
    output_folder = os.path.join(OUTPUT_DIR, label)

    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):

        img_path = os.path.join(input_folder, file)

        try:
            # -----------------------------
            # LOAD IMAGE
            # -----------------------------
            image = Image.open(img_path).convert("L")
            original = np.array(image)

            # -----------------------------
            # PREPROCESS
            # -----------------------------
            input_tensor = transform(image).unsqueeze(0).to(device)

            # -----------------------------
            # PREDICT MASK
            # -----------------------------
            with torch.no_grad():
                output = model(input_tensor)

            mask = torch.sigmoid(output)[0][0].cpu().numpy()
            mask = (mask > 0.5).astype(np.uint8) * 255

            # Resize mask back to original size
            mask = cv2.resize(mask, (original.shape[1], original.shape[0]))

            # -----------------------------
            # EXTRACT ROI
            # -----------------------------
            roi = cv2.bitwise_and(original, original, mask=mask)

            # -----------------------------
            # OPTIONAL: CROP TUMOR AREA
            # -----------------------------
            coords = cv2.findNonZero(mask)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                roi = roi[y:y+h, x:x+w]

            # -----------------------------
            # SAVE ROI
            # -----------------------------
            save_path = os.path.join(output_folder, file)
            cv2.imwrite(save_path, roi)

        except Exception as e:
            print(f"Skipped {file}: {e}")

print("✅ ROI Extraction Completed")