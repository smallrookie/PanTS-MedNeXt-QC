"""Locate lesion candidates relative to the pancreatic head, body and tail masks."""

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from pants_qc.targets import GROUP_TARGETS

SUBREGIONS = GROUP_TARGETS["pancreas_subregions"]


def region_trees(masks, affine):
    if any(name not in masks or not masks[name].any() for name in SUBREGIONS):
        return None
    return [cKDTree(nib.affines.apply_affine(affine, np.argwhere(masks[name]))) for name in SUBREGIONS]


def subregion_overlap(masks, coordinates):
    """Fraction of lesion voxels inside each subregion mask; the rest lies outside all three."""
    index = tuple(coordinates.T)
    fractions = {name: float(masks[name][index].mean()) if name in masks and masks[name].any() else None for name in SUBREGIONS}
    inside = [value for value in fractions.values() if value is not None]
    complete = len(inside) == len(SUBREGIONS)
    return {**fractions, "outside_subregions": max(0.0, 1.0 - sum(inside)) if complete else None}


def locate(points, trees, overlap=None, centroid=None):
    if trees is None:
        missing = [name for name in SUBREGIONS if overlap is None or overlap.get(name) is None]
        return {"status": "unavailable", "reason": "All three nonempty pancreatic subregion masks are required.",
                **({"overlap_fractions": overlap, "missing_subregion_masks": missing} if overlap is not None else {})}
    distances = np.column_stack([tree.query(points)[0] for tree in trees])
    nearest = distances.min(axis=1)
    tied = np.isclose(distances, nearest[:, None], atol=1e-6, rtol=0)
    fractions = (tied / tied.sum(axis=1, keepdims=True)).mean(axis=0)
    return {
        "status": "estimated", "method": "nearest_subregion_voxel_in_ras_mm",
        "dominant_region": SUBREGIONS[int(np.argmax(fractions))],
        "nearest_region_fractions": dict(zip(SUBREGIONS, fractions.tolist())),
        "cross_region_candidate": bool(np.count_nonzero(fractions) > 1),
        "mean_nearest_distance_mm": float(nearest.mean()),
        **({"overlap_fractions": overlap} if overlap is not None else {}),
        **({"centroid_nearest_region": SUBREGIONS[int(np.argmin([t.query(centroid)[0] for t in trees]))]}
           if centroid is not None else {}),
    }

