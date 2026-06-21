import numpy as np
import nibabel as nib

def load_segmentation_mask(mask_path):
    """
    Loads nnU-Net segmentation output (.nii)
    """
    nii = nib.load(mask_path)
    mask = nii.get_fdata()
    voxel_spacing = nii.header.get_zooms()
    return mask, voxel_spacing

def compute_tumor_volume(mask, voxel_spacing):
    """
    Computes tumor volume in cubic centimeters (cc).
    """
    tumor_voxels = np.sum(mask > 0)
    voxel_volume = voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2]
    volume_cc = (tumor_voxels * voxel_volume) / 1000.0
    return round(volume_cc, 2)

def compute_bounding_box(mask):
    """
    Computes 3D bounding box of the tumor.
    """
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        return None

    x_min, x_max = coords[0].min(), coords[0].max()
    y_min, y_max = coords[1].min(), coords[1].max()
    z_min, z_max = coords[2].min(), coords[2].max()

    return {
        "x_range": (x_min, x_max),
        "y_range": (y_min, y_max),
        "z_range": (z_min, z_max)
    }
