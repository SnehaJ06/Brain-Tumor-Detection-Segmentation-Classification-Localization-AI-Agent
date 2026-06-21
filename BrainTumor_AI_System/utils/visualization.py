import cv2
import numpy as np

def overlay_mask(image, mask):
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    img[mask > 0] = [0, 0, 255]  # Red tumor

    return img


def overlay_gradcam(image, cam):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

    overlay = cv2.addWeighted(
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
        0.5,
        heatmap,
        0.5,
        0
    )

    return overlay