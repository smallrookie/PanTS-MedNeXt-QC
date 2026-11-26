"""Score predicted masks against the PanTS reference label masks (LabelTe/<case>/segmentations)."""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

TARGETS = ("pancreas", "pancreatic_lesion")
CONNECTIVITY = np.ones((3, 3, 3))


def read_mask(path):
    image = nib.load(path)
    return np.asanyarray(image.dataobj) > 0, image


def lesion_components(truth, prediction):
    """Lesion-level overlap using the same 26-connectivity as the lesion analysis tool."""
    truth_labels, truth_count = ndimage.label(truth, structure=CONNECTIVITY)
    pred_labels, pred_count = ndimage.label(prediction, structure=CONNECTIVITY)
    true_positive = len(set(np.unique(pred_labels[truth])) - {0})
    detected = len(set(np.unique(truth_labels[prediction])) - {0})
    return {"pred_components": pred_count, "pred_components_tp": true_positive,
            "pred_components_fp": pred_count - true_positive,
            "gt_components": truth_count, "gt_components_detected": detected}


def evaluate_against_labels(label_dir, mask_files):
    """Return per-target Dice, volumes and lesion-level overlap; status explains any missing evidence."""
    if label_dir is None:
        return {"status": "label_root_not_set", "targets": {}}
    targets = {}
    for name in TARGETS:
        if name not in mask_files:
            continue
        truth_path = Path(label_dir) / "segmentations" / f"{name}.nii.gz"
        if not truth_path.is_file():
            return {"status": "label_missing", "targets": {}}
        truth, truth_image = read_mask(truth_path)
        prediction, pred_image = read_mask(mask_files[name])
        if truth.shape != prediction.shape or not np.allclose(truth_image.affine, pred_image.affine, rtol=1e-4, atol=1e-3):
            return {"status": "grid_mismatch", "targets": {}}
        truth_voxels, pred_voxels = int(truth.sum()), int(prediction.sum())
        overlap = int((truth & prediction).sum())
        voxel_cc = float(abs(np.linalg.det(truth_image.affine[:3, :3])) / 1000)
        item = {
            "gt_voxels": truth_voxels, "pred_voxels": pred_voxels, "intersection_voxels": overlap,
            "dice": 2 * overlap / (truth_voxels + pred_voxels) if truth_voxels + pred_voxels else None,
            "gt_volume_cc": truth_voxels * voxel_cc, "pred_volume_cc": pred_voxels * voxel_cc,
        }
        if name == "pancreatic_lesion":
            item.update(lesion_components(truth, prediction))
        targets[name] = item
    return {"status": "ok" if targets else "no_target_masks", "targets": targets}
