import torch
import numpy as np
import cv2
from torchvision import transforms
from PIL import Image
from timm import create_model
from efficientnet_pytorch import EfficientNet

# Utils
from utils.localization import get_bounding_box, draw_bbox
from utils.measurements import compute_area, compute_centroid, compute_volume
from utils.visualization import overlay_mask, overlay_gradcam
from utils.gradcam import GradCAM

# Models
from models.unet_model import UNet

# -------------------------------
# DEVICE
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# LOAD DETECTION MODEL (EfficientNet)
# -------------------------------
detector = EfficientNet.from_pretrained("efficientnet-b3", num_classes=2)
detector.load_state_dict(torch.load("weights/detector.pth", map_location=device))
detector = detector.to(device)
detector.eval()

# -------------------------------
# LOAD SEGMENTATION MODEL
# -------------------------------
unet = UNet().to(device)
unet.load_state_dict(torch.load("weights/unet_segmenter.pth", map_location=device))
unet.eval()

# -------------------------------
# LOAD CLASSIFICATION MODEL (ViT)
# -------------------------------
class_names = ["glioma", "meningioma", "pituitary"]

classifier = create_model(
    "vit_base_patch16_224",
    pretrained=False,
    num_classes=3
)

classifier.load_state_dict(torch.load("weights/classifier_vit.pth", map_location=device))
classifier = classifier.to(device)
classifier.eval()

# -------------------------------
# TRANSFORMS
# -------------------------------
det_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

seg_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256,256)),
    transforms.ToTensor()
])

cls_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

# -------------------------------
# MAIN PIPELINE
# -------------------------------
def run_pipeline(image):

    if isinstance(image, Image.Image):
        image = np.array(image.convert("L"))

    original = image.copy()

    # ============================
    # 1️⃣ DETECTION (IMPORTANT FIX)
    # ============================
    det_input = det_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        det_out = detector(det_input)
        det_pred = torch.argmax(det_out, dim=1).item()

    # Assuming:
    # 0 = No Tumor
    # 1 = Tumor

    if det_pred == 0:
        return {
            "tumor_detected": False,
            "message": "No tumor detected"
        }

    # ============================
    # 2️⃣ SEGMENTATION
    # ============================
    seg_input = seg_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_mask = unet(seg_input)

    mask = pred_mask[0][0].cpu().numpy()
    mask = (mask > 0.5).astype(np.uint8)

    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))

    # ============================
    # 3️⃣ ROI
    # ============================
    roi = image * mask
    # Crop bounding box (IMPORTANT)
    bbox = get_bounding_box(mask)

    if bbox is not None:
      x, y, w, h = bbox
      roi = roi[y:y+h, x:x+w]
    else:
      roi = image  # fallback

    # ============================
    # 4️⃣ CLASSIFICATION
    # ============================
    roi_resized = cv2.resize(roi, (224,224))
    roi_tensor = cls_transform(roi_resized).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = classifier(roi_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()

    tumor_type = class_names[pred_class]
    confidence = float(probs[0][pred_class].cpu().numpy())

    # ============================
    # 5️⃣ GRAD-CAM
    # ============================
    target_layer = classifier.blocks[-1].norm1

    gradcam = GradCAM(classifier, target_layer)
    cam = gradcam.generate(roi_tensor)

    # ============================
    # 6️⃣ MEASUREMENTS
    # ============================
    area = compute_area(mask)
    centroid = compute_centroid(mask)
    volume = compute_volume(area)

    # ============================
    # 7️⃣ LOCALIZATION
    # ============================
    bbox = get_bounding_box(mask)
    bbox_img = draw_bbox(original, bbox)

    # ============================
    # 8️⃣ VISUALS
    # ============================
    mask_overlay = overlay_mask(original, mask)
    gradcam_overlay = overlay_gradcam(roi_resized, cam)

    # ============================
    # FINAL OUTPUT
    # ============================
    return {
        "tumor_detected": True,
        "tumor_type": tumor_type,
        "confidence": confidence,
        "area": area,
        "centroid": centroid,
        "volume": volume,
        "bbox": bbox,
        "mask_overlay": mask_overlay,
        "bbox_image": bbox_img,
        "gradcam": gradcam_overlay
    }