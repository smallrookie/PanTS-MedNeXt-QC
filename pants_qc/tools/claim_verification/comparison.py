"""Side-by-side listings of reported values and segmentation candidates."""

from .matching import attributes, is_pancreatic_lesion, mapped_slice_evidence
from .verification import requires_candidate, verify_attribute


def candidate_comparisons(claims, analysis, lesions, mapping):
    observations = {}
    for claim in claims:
        if not is_pancreatic_lesion(claim) or claim["present"] is False:
            continue
        measured_attributes = {attribute: value for attribute, value in attributes(claim).items()
                               if requires_candidate(claim, attribute)}
        by_candidate = {}
        for identifier, lesion in lesions.items():
            by_candidate[identifier] = {}
            for attribute, value in measured_attributes.items():
                record = verify_attribute(claim, attribute, value, analysis, lesion)
                by_candidate[identifier][attribute] = {key: record[key] for key in ("status", "observed", "difference")}
        observations[claim["id"]] = {
            "mapped_slice": mapped_slice_evidence(claim, lesions, mapping),
            "candidates": by_candidate,
        }
    return observations


def lesion_side_by_side(claims, analysis, lesions):
    """List reported and segmented location, size and volume together; no verdicts."""
    tables = {}
    for claim in claims:
        if not is_pancreatic_lesion(claim):
            continue
        rows = {}
        for identifier, lesion in lesions.items():
            location, measurement = lesion["location"], lesion["measurement"]
            rows[identifier] = {
                "location": {"reported": claim["locations"] or None,
                             "overlap_fractions": location.get("overlap_fractions"),
                             "nearest_region_fractions": location.get("nearest_region_fractions"),
                             "centroid_region": location.get("centroid_nearest_region")},
                "size_mm": {"reported": claim["diameters_mm"],
                            "observed": [measurement["long_mm"], measurement["perpendicular_extent_mm"]]},
                "volume_cc": {"reported": claim["volume_cc"], "observed": lesion["volume_cc"]},
                "mean_hu": {"reported": claim.get("mean_hu"), "observed": lesion.get("mean_hu")},
            }
        tables[claim["id"]] = {
            "reported_present": claim["present"], "reported_count": claim["count"],
            "section": claim["section"], "source_text": claim["source_text"],
            "correspondence": "unconfirmed",
            "note": "Values are listed side by side; no agreement is judged. Candidate count: "
                    f'{len(lesions)}; a reported lesion with no comparable candidate may be a missed segmentation.',
            "candidates": rows,
        }
    return tables

