import os
from segmentation.postprocess import load_segmentation_mask, compute_tumor_volume

def segment_glioma(nii_path):
    output_dir = "outputs/nnunet"

    os.system(
        f"nnUNetv2_predict -i {nii_path} -o {output_dir} -d Dataset001_BraTS -c 3d_fullres"
    )

    pred_mask = os.path.join(output_dir, os.listdir(output_dir)[0])
    mask, spacing = load_segmentation_mask(pred_mask)
    volume_cc = compute_tumor_volume(mask, spacing)

    print(f"Tumor Volume: {volume_cc} cc")
    return mask, volume_cc
