class DecisionController:
    """
    Decision controller that determines
    whether to stop, classify, localize, or segment
    based on input type and model outputs.
    """

    def __init__(self):
        pass

    def decide_after_detection(self, tumor_detected):
        if not tumor_detected:
            return {
                "action": "STOP",
                "message": "No tumor detected. Further analysis not required."
            }
        return {"action": "PROCEED"}

    def decide_segmentation_strategy(self, input_type, tumor_type):
        """
        input_type: '2D' or '3D'
        tumor_type: glioma / meningioma / pituitary
        """

        if input_type == "2D":
            if tumor_type == "glioma":
                return {
                    "action": "LOCALIZE_2D",
                    "message": "Glioma detected in 2D image. Upload .nii MRI for accurate segmentation."
                }
            else:
                return {
                    "action": "LOCALIZE_2D",
                    "message": f"{tumor_type.capitalize()} detected. Performing slice-level localization."
                }

        if input_type == "3D":
            if tumor_type == "glioma":
                return {
                    "action": "SEGMENT_3D",
                    "message": "Performing full 3D glioma segmentation."
                }
            else:
                return {
                    "action": "LOCALIZE_3D_APPROX",
                    "message": f"{tumor_type.capitalize()} detected. Performing approximate 3D localization."
                }
