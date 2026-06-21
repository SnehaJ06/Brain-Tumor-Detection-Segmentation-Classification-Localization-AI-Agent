from PIL import Image
import nibabel as nib
import numpy as np

def load_nii(nii_path):
    nii = nib.load(nii_path)
    return nii.get_fdata()

def extract_slices(volume, num_slices=5):
    z_mid = volume.shape[2] // 2
    offsets = np.linspace(-10, 10, num_slices).astype(int)

    slices = []
    for o in offsets:
        z = z_mid + o
        if 0 <= z < volume.shape[2]:
            slice_2d = volume[:, :, z]
            slice_2d = normalize_slice(slice_2d)
            slice_img = Image.fromarray(slice_2d).convert("RGB")
            slices.append(slice_img)

    return slices

def normalize_slice(slice_2d):
    slice_2d = slice_2d - slice_2d.min()
    slice_2d = slice_2d / (slice_2d.max() + 1e-6)
    return (slice_2d * 255).astype("uint8")
