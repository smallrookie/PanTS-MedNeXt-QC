"""Analyze segmented candidates; measurements are evidence, not report verdicts."""

import json
from itertools import product

import nibabel as nib
import numpy as np
from scipy import ndimage

from pants_qc.errors import EvidenceUnavailable
from pants_qc.tools.base import BaseTool
from pants_qc.paths import resolve_path
from .geometry import DEFINITION, measure_component, save_evidence, save_plane
from .location import locate, region_trees, subregion_overlap

UNIT_TO_MM = {"mm": 1.0, "meter": 1000.0, "micron": 0.001}
ATTENUATION_DEFINITION = "scaled_ct_mask_voxel_mean_and_population_sd"


def affine_mm(image, unit):
    affine = image.affine.copy()
    affine[:3] *= UNIT_TO_MM[unit]
    return affine


def read_mask(path, ct, ct_affine, ct_unit):
    image = nib.as_closest_canonical(nib.load(resolve_path(path)))
    mask_unit = image.header.get_xyzt_units()[0]
    mask_affine = affine_mm(image, ct_unit if mask_unit == "unknown" else mask_unit)
    if image.shape != ct.shape or not np.allclose(mask_affine, ct_affine, atol=1e-4, rtol=0):
        raise EvidenceUnavailable("mask_grid_mismatch", f"Mask does not match the CT voxel grid: {path}")
    return np.asanyarray(image.dataobj).astype(bool)


def attenuation(values):
    if not values.size or not np.isfinite(values).all():
        return {"mean_hu": None, "sd_hu": None}
    return {"mean_hu": float(values.mean(dtype=np.float64)), "sd_hu": float(values.std(dtype=np.float64))}


def analyze_candidate(index, bounds, labels, *, ct, ct_values, masks, affine, native_affine, voxel_volume, trees,
                      output, multi_planar):
    """Measure one connected lesion component and save its evidence slices."""
    canonical_to_native = np.linalg.inv(native_affine) @ affine
    native_axis = int(np.argmax(np.abs(canonical_to_native[:3, 2])))
    component = labels[bounds] == index
    offset = np.array([bound.start for bound in bounds])
    coordinates = np.argwhere(component) + offset
    world = nib.affines.apply_affine(affine, coordinates)
    measurement = measure_component(component, offset, affine)
    z = measurement["canonical_slice_index"]
    measurement["native_slice_axis"] = native_axis
    measurement["native_slice_index"] = int(round(nib.affines.apply_affine(canonical_to_native, [0, 0, z])[native_axis]))
    measurement["index_base"] = 0
    measurement["reported_image_number"] = None
    for name in ("long", "extent"):
        measurement[f"{name}_endpoints_native_ijk"] = nib.affines.apply_affine(
            np.linalg.inv(native_affine), measurement[f"{name}_endpoints_ras_mm"],
        ).tolist()
    lesion_id = f"lesion_{index:03d}"
    evidence = output / f"{lesion_id}_axial.png"
    save_evidence(ct, masks, component, offset, measurement, affine, evidence, lesion_id)
    evidence_slices = {"axial": str(evidence)}
    if multi_planar:
        center = np.rint(coordinates.mean(axis=0)).astype(int)
        for axis, plane in ((0, "sagittal"), (1, "coronal")):
            path = output / f"{lesion_id}_{plane}.png"
            save_plane(ct, masks, component, offset, affine, path, axis, int(center[axis]),
                       f"{lesion_id}; {plane}; canonical index {center[axis]} (zero-based)")
            evidence_slices[plane] = str(path)
    corners = np.array(list(product(*[(bound.start, bound.stop - 1) for bound in bounds])))
    native_corners = np.rint(nib.affines.apply_affine(canonical_to_native, corners)).astype(int)
    return {
        "lesion_id": lesion_id, "component_label": index,
        "voxel_count": len(coordinates), "volume_cc": float(len(coordinates) * voxel_volume / 1000),
        **attenuation(ct_values[bounds][component]),
        "centroid_ras_mm": world.mean(axis=0).tolist(),
        "centroid_native_ijk": nib.affines.apply_affine(canonical_to_native, coordinates.mean(axis=0)).tolist(),
        "bounding_box_canonical_ijk": [[bound.start, bound.stop] for bound in bounds],
        "bounding_box_native_ijk": np.column_stack((native_corners.min(axis=0), native_corners.max(axis=0) + 1)).tolist(),
        "location": locate(world, trees, subregion_overlap(masks, coordinates), world.mean(axis=0)), "measurement": measurement,
        "evidence_slice": str(evidence),
        "evidence_slices": evidence_slices,
    }


class PanTS_Lesion_Analysis_Tool(BaseTool):
    def __init__(self):
        super().__init__(
            tool_name="PanTS_Lesion_Analysis_Tool", tool_version="1.0.0",
            tool_description=(
                "Analyze binary PanTS masks on the CT grid. Measures mask volumes and HU, "
                "separates pancreatic lesion candidates with 26-connectivity, estimates subregion "
                "location, measures slice Feret diameter and perpendicular extent, and saves evidence PNGs. "
                "Uses physical CT coordinates and acquisition-plane calipers."
            ),
            input_types={
                "image_path": "str - Required original CT NIfTI with known spatial units and voxel values in HU after NIfTI scaling.",
                "mask_files": "dict[str, str] - Required target-to-binary-NIfTI paths returned by PanTS_Seg_Tool.",
                "output_dir": "str - Required directory for analysis result.json and evidence PNGs.",
                "multi_planar": "bool - Optional; default False. Export coronal/sagittal candidate evidence for follow-up review.",
                "spatial_unit_override": "str - Optional verified physical unit for a CT with an unset NIfTI unit.",
            },
            output_type="dict - status, mask_measurements, lesion_detection, lesions, geometry, measurement_definition, result_path.",
            demo_commands=[{
                "command": 'execution = tool.execute(image_path="/data/PanTS_00009001/ct.nii.gz", mask_files={"pancreatic_lesion": "/data/lesion.nii.gz"}, output_dir="outputs/qc/PanTS_00009001/lesion_analysis")',
                "description": "Analyze segmented lesion candidates and export measured evidence slices.",
            }],
        )

    def execute(self, image_path, mask_files, output_dir, multi_planar=False, *, spatial_unit_override=None):
        image_path = resolve_path(image_path)
        reference = nib.load(image_path)
        header_unit = reference.header.get_xyzt_units()[0]
        ct_unit = spatial_unit_override if header_unit == "unknown" else header_unit
        if ct_unit not in UNIT_TO_MM:
            raise EvidenceUnavailable("unknown_spatial_unit", f"CT spatial units are unavailable or unsupported: {image_path}")
        ct = nib.as_closest_canonical(reference)
        affine = affine_mm(ct, ct_unit)
        native_affine = affine_mm(reference, ct_unit)
        voxel_volume = float(abs(np.linalg.det(affine[:3, :3])))
        masks = {name: read_mask(path, ct, affine, ct_unit) for name, path in mask_files.items()}
        ct_values = np.asanyarray(ct.dataobj)
        volumes = {
            name: {"voxel_count": int(mask.sum()), "volume_cc": float(mask.sum() * voxel_volume / 1000),
                   **attenuation(ct_values[mask])}
            for name, mask in masks.items()
        }
        if "kidney_left" in volumes and "kidney_right" in volumes:
            volumes["kidneys"] = {
                key: volumes["kidney_left"][key] + volumes["kidney_right"][key]
                for key in ("voxel_count", "volume_cc")
            }
            volumes["kidneys"].update(attenuation(ct_values[masks["kidney_left"] | masks["kidney_right"]]))
        output = resolve_path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        lesions = []
        detection = {"status": "not_requested", "candidate_count": None}
        if "pancreatic_lesion" in masks:
            labels, count = ndimage.label(masks["pancreatic_lesion"], structure=np.ones((3, 3, 3)))
            detection = {"status": "candidates_detected" if count else "no_candidates_detected", "candidate_count": count}
            trees = region_trees(masks, affine) if count else None
            for index, bounds in enumerate(ndimage.find_objects(labels), start=1):
                lesions.append(analyze_candidate(
                    index, bounds, labels, ct=ct, ct_values=ct_values, masks=masks, affine=affine,
                    native_affine=native_affine, voxel_volume=voxel_volume, trees=trees,
                    output=output, multi_planar=multi_planar,
                ))
        normal = np.cross(affine[:3, 0], affine[:3, 1])
        normal /= np.linalg.norm(normal)
        result_path = output / "result.json"
        result = {
            "status": "success", "image_path": str(image_path), "output_dir": str(output),
            "mask_measurements": volumes, "lesion_detection": detection, "lesions": lesions,
            "geometry": {
                "coordinate_system": "RAS+", "spatial_unit": "mm", "voxel_volume_mm3": voxel_volume,
                "mask_units": "CT units on the identical voxel grid; derived masks may omit the unit header",
                "canonical_affine_mm": affine.tolist(), "native_affine_mm": native_affine.tolist(),
                "slice_normal_ras": normal.tolist(),
                "obliquity_degrees": float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1)))),
            },
            "measurement_definition": DEFINITION,
            "attenuation_definition": ATTENUATION_DEFINITION,
            "volume_definition": "binary_mask_voxel_volume_v1", "mask_files": {key: str(resolve_path(path)) for key, path in mask_files.items()},
            "connectivity": 26, "result_path": str(result_path),
        }
        if header_unit == "unknown":
            result["geometry"]["ct_spatial_unit_override"] = ct_unit
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result
