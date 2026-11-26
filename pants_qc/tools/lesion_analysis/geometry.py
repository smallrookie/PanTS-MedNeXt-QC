"""Contour calipers in the physical acquisition plane, without resampling."""

import nibabel as nib
import numpy as np
from scipy.spatial import ConvexHull, distance
from skimage.measure import find_contours

DEFINITION = "max_in_plane_feret_with_perpendicular_extent_v1"


def contours(mask):
    return [points - 1 for points in find_contours(np.pad(mask, 1), 0.5)]


def plane_basis(affine, axes=(0, 1)):
    first = affine[:3, axes[0]] / np.linalg.norm(affine[:3, axes[0]])
    normal = np.cross(affine[:3, axes[0]], affine[:3, axes[1]])
    normal /= np.linalg.norm(normal)
    return np.column_stack((first, np.cross(normal, first)))


def measure_component(component, offset, affine):
    """Select the slice with maximum contour Feret distance for one 3D component."""
    basis = plane_basis(affine)
    metric = basis.T @ affine[:3, :2]
    best = None
    for local_z in range(component.shape[2]):
        plane = component[:, :, local_z]
        if not plane.any():
            continue
        points = np.concatenate(contours(plane)) + offset[:2]
        physical = points @ metric.T
        hull = ConvexHull(physical)
        vertices = hull.vertices
        lengths = distance.squareform(distance.pdist(physical[vertices]))
        a, b = np.unravel_index(np.argmax(lengths), lengths.shape)
        length = float(lengths[a, b])
        if best is not None and length <= best["long_mm"]:
            continue
        ends = physical[vertices[[a, b]]]
        direction = (ends[1] - ends[0]) / length
        perpendicular = np.array([-direction[1], direction[0]])
        projections = physical @ perpendicular
        along = physical @ direction
        center = (along.min() + along.max()) / 2
        extent = center * direction + np.array([projections.min(), projections.max()])[:, None] * perpendicular
        z = int(local_z + offset[2])
        long_ijk = np.column_stack((points[vertices[[a, b]]], [z, z]))
        extent_ijk = np.column_stack((extent @ np.linalg.inv(metric).T, [z, z]))
        best = {
            "definition": DEFINITION, "canonical_slice_index": z,
            "long_mm": length, "perpendicular_extent_mm": float(np.ptp(projections)),
            "long_endpoints_canonical_ijk": long_ijk.tolist(),
            "extent_endpoints_canonical_ijk": extent_ijk.tolist(),
        }
    for name in ("long", "extent"):
        best[f"{name}_endpoints_ras_mm"] = nib.affines.apply_affine(
            affine, best[f"{name}_endpoints_canonical_ijk"],
        ).tolist()
    return best


def save_evidence(ct, masks, component, offset, measurement, affine, path, lesion_id):
    """Render the measured slice with physical calipers and mask contours."""
    title = (
        f"{lesion_id}; canonical slice {measurement['canonical_slice_index']} (zero-based)\n"
        f"Feret {measurement['long_mm']:.2f} mm; perpendicular extent {measurement['perpendicular_extent_mm']:.2f} mm"
    )
    calipers = [
        (np.asarray(measurement[f"{name}_endpoints_canonical_ijk"])[:, :2], color, label)
        for name, color, label in (
            ("long", "red", "Feret diameter"),
            ("extent", "cyan", "Perpendicular extent"),
        )
    ]
    save_plane(ct, masks, component, offset, affine, path, 2, measurement["canonical_slice_index"], title, calipers)


def save_plane(ct, masks, component, offset, affine, path, axis, index, title, calipers=()):
    """Render any canonical acquisition plane through the selected candidate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes = [dim for dim in range(3) if dim != axis]
    metric = plane_basis(affine, axes).T @ affine[:3, axes]
    margin = np.ceil(10 / np.linalg.norm(affine[:3, axes], axis=0)).astype(int)
    start = np.maximum(0, offset[axes] - margin)
    stop = np.minimum(np.asarray(ct.shape)[axes], offset[axes] + np.asarray(component.shape)[axes] + margin)
    crop = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
    selection = list(crop)
    selection.insert(axis, index)
    selection = tuple(selection)
    image = np.asarray(ct.dataobj[selection], dtype=float)
    x, y = np.meshgrid(
        np.arange(start[0], stop[0] + 1) - 0.5,
        np.arange(start[1], stop[1] + 1) - 0.5, indexing="ij",
    )
    edges = np.stack((x, y), axis=-1) @ metric.T
    fig, ax = plt.subplots(figsize=(8, 8), dpi=140)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.15, top=0.9)
    ax.pcolormesh(edges[:, :, 0].T, edges[:, :, 1].T, image.T,
                  cmap="gray", vmin=-160, vmax=240, shading="flat")
    anatomy = {
        "pancreas": ("lime", "Pancreas"),
        "pancreas_head": ("orange", "Pancreatic head"),
        "pancreas_body": ("yellow", "Pancreatic body"),
        "pancreas_tail": ("magenta", "Pancreatic tail"),
    }
    for target, (color, label) in anatomy.items():
        if target in masks:
            for part, points in enumerate(contours(masks[target][selection])):
                projected = (points + start) @ metric.T
                ax.plot(*projected.T, color=color, linewidth=0.7, label=label if part == 0 else None)
    for part, points in enumerate(contours(np.take(component, index - offset[axis], axis=axis))):
        projected = (points + offset[axes]) @ metric.T
        ax.plot(*projected.T, color="red", linewidth=1.2, label="Lesion outline" if part == 0 else None)
    for endpoints, color, label in calipers:
        points = endpoints @ metric.T
        ax.plot(*points.T, color=color, linestyle="--", marker="+", linewidth=1.2, label=label)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Acquisition plane coordinate 1 (mm)")
    ax.set_ylabel("Acquisition plane coordinate 2 (mm)")
    fig.suptitle(title, y=0.975)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.02),
                   ncols=len(handles), fontsize=8, handlelength=1.2, handletextpad=0.35,
                   columnspacing=0.65, facecolor="#252525",
                   edgecolor="none", framealpha=1, labelcolor="white")
    fig.savefig(path, dpi=fig.dpi, bbox_inches=fig.bbox_inches)
    plt.close(fig)
