"""Compute one report attribute's observation from the segmentation evidence; never a verdict."""

from itertools import zip_longest

from .matching import required_masks


def record_values(result, reported, observed, unit):
    if isinstance(observed, list):
        difference = [actual - expected if actual is not None and expected is not None else None
                      for expected, actual in zip_longest(reported, observed)]
    else:
        difference = observed - reported
    return {**result, "status": "measured", "observed": observed, "difference": difference, "unit": unit}


def requires_candidate(claim, attribute):
    return claim["subject_type"] == "lesion" and attribute in ("size", "location", "volume", "mean_hu")


def verify_attribute(claim, attribute, value, analysis, lesion=None):
    masks = required_masks(claim, attribute)
    result = {"status": "not_verified",
              "required_masks": masks, "observed": None, "model_observation": "unknown",
              "matched_lesion_id": None, "evidence_slices": {}, "difference": None}
    if attribute == "mean_hu":
        result.update(reported_hu_plus_minus=claim.get("hu_plus_minus"),
                      reported_hu_spread_kind=claim.get("hu_spread_kind"), observed_hu_sd=None)
    if not masks:
        return {**result, "status": "unsupported", "reason": "No compatible image tool is available for this attribute."}
    volumes = analysis["mask_measurements"]
    if any(target not in volumes for target in masks):
        return {**result, "reason": "Required masks have not been measured."}
    if requires_candidate(claim, attribute) and lesion is None:
        return {**result, "status": "unmatched", "reason": "No image candidate is linked to this claim."}
    if lesion is not None:
        result.update(matched_lesion_id=lesion["lesion_id"],
                      evidence_slices=lesion["evidence_slices"])
    if attribute in ("presence", "count"):
        count = analysis["lesion_detection"]["candidate_count"]
        if count is None:
            return {**result, "reason": "Pancreatic lesion segmentation did not provide a candidate count."}
        if attribute == "count":
            return record_values(result, value, count, "count")
        slices = {item["lesion_id"]: item["evidence_slices"] for item in analysis["lesions"]}
        return {**result, "observed": count > 0, "status": "observed",
                "candidate_count": count, "evidence_slices": slices,
                "reason": "Lesion presence is based on the segmentation candidate count."}
    if attribute == "location":
        location = lesion["location"]
        if location["status"] != "estimated":
            return {**result, "reason": "Pancreatic subregion evidence is unavailable."}
        return {**result, "status": "observed", "observed": location,
                "reason": "Lesion location was estimated from the nearest pancreatic subregion."}
    if attribute == "volume":
        observed = lesion["volume_cc"] if lesion is not None else volumes[claim["target"]]["volume_cc"]
        return record_values(result, value, observed, "cc")
    if attribute == "mean_hu":
        measurements = lesion if lesion is not None else volumes.get(claim["target"], {})
        mean = measurements.get("mean_hu")
        if mean is None:
            return {**result, "reason": "No finite HU measurement is available for the required mask."}
        return record_values({**result, "observed_hu_sd": measurements["sd_hu"]}, value, mean, "HU")
    measurement = lesion["measurement"]
    observed = [measurement["long_mm"], measurement["perpendicular_extent_mm"]]
    if claim["diameters_mm"] is None:
        return {**result, "status": "not_verified", "observed": observed,
                "reason": "Reported diameter units are unspecified; values cannot be converted to mm."}
    return record_values(result, value, observed, "mm")

