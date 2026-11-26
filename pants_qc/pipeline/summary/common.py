"""Labels and helpers shared by the summary builders and the Markdown renderer."""

from pants_qc.status import public_qc_status
from pants_qc.tools.report_review.sections import rule_sections


def image_links(slices, prefix=""):
    links = []
    for name, value in slices.items():
        label = f"{prefix}{name}"
        if isinstance(value, dict):
            links.extend(image_links(value, label + "."))
        else:
            links.append({"label": label, "path": value})
    return links


def subject_label(source):
    target = source["target"]
    label = target.replace("_", " ")
    if source["subject_type"] == "lesion" and not target.endswith("_lesion"):
        label += " lesion"
    return label


STATUS_LABELS = {
    "needs_review": "Needs review",
    "consistent": "Report and imaging agree",
    "not_assessable": "Not assessable",
}


STRUCTURE_LABELS = {
    "kidney_left": "Left kidney", "kidney_right": "Right kidney", "kidneys": "Both kidneys",
    "pancreas_head": "Pancreatic head", "pancreas_body": "Pancreatic body", "pancreas_tail": "Pancreatic tail",
}
MEASUREMENT_LABELS = {"size": "Dimensions", "volume": "Volume", "count": "Count", "mean_hu": "Mean attenuation"}
MEASUREMENT_NOTE = "Difference is the CT segmentation value minus the reported value."


def structure_label(source):
    if source["subject_type"] == "organ" and source["target"] in STRUCTURE_LABELS:
        return STRUCTURE_LABELS[source["target"]]
    if source["subject_type"] == "lesion" and source["target"] == "pancreas":
        return "Pancreatic lesion"
    return subject_label(source).capitalize()


def impression_text(report, review):
    """Return the Impression excerpt: empty when the report has none, None when no report text is available."""
    sections = review.get("report_sections")
    if sections is None and report.get("text"):
        sections = rule_sections(report["text"])
    return None if sections is None else sections["impression"].strip()


def summary_fields(case):
    rounds = case["follow_up_rounds"]
    actions = [action for round_ in rounds for action in round_["actions"] if action["status"] == "completed"]
    return {
        "case_id": case["case_id"], "status": public_qc_status(case["qc_status"]),
        "coverage": case["claim_verification"]["coverage"],
        "completed_follow_up": {
            "rounds": len(rounds),
            "additional_targets": list(dict.fromkeys(target for action in actions if action["action"] == "acquire_masks" for target in action["targets"])),
            "multi_planar_evidence": any(action["action"] == "multi_planar_evidence" for action in actions),
        },
        "measurement_note": MEASUREMENT_NOTE,
        **({"follow_up_failure": case["follow_up_failure"]} if case.get("follow_up_failure") else {}),
    }
