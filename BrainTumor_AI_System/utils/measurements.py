import numpy as np

def compute_area(mask):
    return int(np.sum(mask > 0))


def compute_centroid(mask):
    coords = np.column_stack(np.where(mask > 0))

    if len(coords) == 0:
        return (0, 0)

    y, x = coords.mean(axis=0)
    return (int(x), int(y))


def compute_volume(area, pixel_spacing=1.0):
    return area * pixel_spacing