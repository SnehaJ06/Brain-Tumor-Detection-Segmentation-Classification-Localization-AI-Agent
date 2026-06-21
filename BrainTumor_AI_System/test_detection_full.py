import os
from PIL import Image
from models.detection_model import detect_tumor

TEST_DATA_DIR = "data/detection_kaggle"

total_images = 0
correct_predictions = 0

tp = fp = tn = fn = 0

for label_name in os.listdir(TEST_DATA_DIR):
    label_path = os.path.join(TEST_DATA_DIR, label_name)

    if not os.path.isdir(label_path):
        continue

    label = label_name.lower()
    if label not in ["yes", "no"]:
        continue

    for file in os.listdir(label_path):
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(label_path, file)
            img = Image.open(img_path).convert("RGB")

            pred = detect_tumor([img])
            actual = (label == "yes")

            total_images += 1
            if pred == actual:
                correct_predictions += 1

            if pred and actual:
                tp += 1
            elif pred and not actual:
                fp += 1
            elif not pred and not actual:
                tn += 1
            elif not pred and actual:
                fn += 1

accuracy = correct_predictions / total_images * 100 if total_images > 0 else 0

print("\n=== Detection Evaluation Results ===")
print(f"Total images tested: {total_images}")
print(f"Accuracy: {accuracy:.2f}%")
print(f"True Positives: {tp}")
print(f"False Positives: {fp}")
print(f"True Negatives: {tn}")
print(f"False Negatives: {fn}")
