"""Tool capabilities and spatial evidence for agent-selected lesion matches."""

from pants_qc.targets import GROUP_TARGETS

REGIONS = GROUP_TARGETS["pancreas_subregions"]


def is_pancreatic_lesion(claim):
    return claim["subject_type"] == "lesion" and (
        claim["target"] in ["pancreatic_lesion", "pancreas", *REGIONS]
    )


def attributes(claim):
    values = {
        "size": (claim["diameters_mm"] or claim["diameters"]) or None,
        "volume": claim["volume_cc"],
        "mean_hu": claim.get("mean_hu"),
    }
    if claim["subject_type"] == "lesion":
        values = {"presence": claim["present"], "count": claim["count"],
                  "location": claim["locations"] or None, **values}
    return {name: value for name, value in values.items() if value is not None}


def required_masks(claim, attribute):
    if claim["subject_type"] == "organ":
        if attribute not in ("volume", "mean_hu"):
            return []
        if claim["target"] == "kidneys":
            return ["kidney_left", "kidney_right"]
        organs = GROUP_TARGETS["multi_organ"] + REGIONS
        return [claim["target"]] if claim["target"] in organs else []
    if is_pancreatic_lesion(claim):
        return ["pancreatic_lesion", "pancreas", *(REGIONS if attribute == "location" else [])]
    return []


def mapped_slice_evidence(claim, lesions, mapping):
    number = claim["reported_image_number"]
    if number is None or mapping is None:
        return None
    index = number * mapping.step + mapping.offset
    return {
        "native_axis": mapping.axis, "native_index": index,
        "bounding_box_contains_slice": {
            key: lesion["bounding_box_native_ijk"][mapping.axis][0] <= index
            < lesion["bounding_box_native_ijk"][mapping.axis][1]
            for key, lesion in lesions.items()
        },
    }
