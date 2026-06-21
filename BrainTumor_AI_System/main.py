from utils.image_utils import load_image
from utils.nii_utils import load_nii, extract_slices
from models.detection_model import detect_tumor
from models.classification_model import classify_tumor
from segmentation.nnunet_infer import segment_glioma
from utils.localization import localize_2d, localize_3d
from controller.decision_controller import DecisionController

def run_pipeline(input_path):

    controller = DecisionController()

    # 1. INPUT TYPE CHECK
    is_nii = input_path.endswith(".nii")
    input_type = "3D" if is_nii else "2D"

    if is_nii:
        volume = load_nii(input_path)
        slices = extract_slices(volume)
    else:
        image = load_image(input_path)
        slices = [image]

    # 2. DETECTION
    tumor_detected = detect_tumor(slices)
    decision = controller.decide_after_detection(tumor_detected)

    if decision["action"] == "STOP":
        print(decision["message"])
        return

    # 3. CLASSIFICATION
    tumor_type = classify_tumor(slices)
    print(f"Tumor Type: {tumor_type}")

    # 4. SEGMENTATION / LOCALIZATION DECISION
    decision = controller.decide_segmentation_strategy(input_type, tumor_type)
    print(decision["message"])

    if decision["action"] == "SEGMENT_3D":
        segment_glioma(input_path)

    elif decision["action"] == "LOCALIZE_2D":
        localize_2d(slices[0])

    elif decision["action"] == "LOCALIZE_3D_APPROX":
        localize_3d(volume)

if __name__ == "__main__":
    run_pipeline("sample_input.jpg")
