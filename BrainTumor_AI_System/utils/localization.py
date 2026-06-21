import cv2
import numpy as np

def get_bounding_box(mask):
    mask = mask.astype(np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)

    return (x, y, w, h)


def draw_bbox(image, bbox):
    if bbox is None:
        return image

    x, y, w, h = bbox
    img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    cv2.rectangle(img, (x,y), (x+w, y+h), (0,255,0), 2)

    return img