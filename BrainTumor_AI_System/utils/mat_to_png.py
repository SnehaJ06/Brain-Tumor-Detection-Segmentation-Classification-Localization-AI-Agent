import os
import numpy as np
import cv2
import scipy.io
import h5py
from tqdm import tqdm

MAT_DIR = "data/segmentation_mat/raw_mat"
IMG_DIR = "data/segmentation_png/images"
MASK_DIR = "data/segmentation_png/masks"

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(MASK_DIR, exist_ok=True)

def normalize(img):
    img = img - np.min(img)
    img = img / (np.max(img) + 1e-6)
    return (img * 255).astype(np.uint8)

def load_mat_file(path):
    try:
        # Try scipy first
        data = scipy.io.loadmat(path)
        cjdata = data['cjdata']
        image = cjdata[0][0][2]
        mask  = cjdata[0][0][3]
    except:
        # Fallback to h5py (v7.3)
        with h5py.File(path, 'r') as f:
            cjdata = f['cjdata']
            image = np.array(cjdata['image']).T
            mask  = np.array(cjdata['tumorMask']).T
    return image, mask

count = 0

for root, dirs, files in os.walk(MAT_DIR):
    for file in tqdm(files):
        if file.endswith(".mat"):
            path = os.path.join(root, file)

            try:
                image, mask = load_mat_file(path)

                image = normalize(image)
                mask = (mask > 0).astype(np.uint8) * 255

                img_name = f"{count}.png"

                cv2.imwrite(os.path.join(IMG_DIR, img_name), image)
                cv2.imwrite(os.path.join(MASK_DIR, img_name), mask)

                count += 1

            except Exception as e:
                print(f"❌ Skipped {file}: {e}")

print("✅ Conversion complete")