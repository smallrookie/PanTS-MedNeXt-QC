"""Render the QC summary as Markdown in clinical reading order."""

from pathlib import Path

from pants_qc.status import NOT_ASSESSABLE, public_qc_status
from .common import STATUS_LABELS
from .formatting import report_prose
from .reasons import render_reasons
from .tables import render_lesion_comparison, render_measurements


CHECK_LABELS = {"inconsistent": "Findings and Impression disagree", "needs_review": "Findings and Impression need review"}


def render_not_assessable(summary):
    info, review = summary["not_assessable"], summary["report_review"]
    lines = [
        f'# Report QC · {summary["case_id"]}', "", f'**{STATUS_LABELS["not_assessable"]}**', "",
        "The report could not be compared with CT segmentation evidence.", "",
        f'**Reason** ({info["stage"].replace("_", " ")}, `{info["code"]}`): {info["reason"]}', "",
        f'The report\'s own consistency review is {review["status"].replace("_", " ")}.',
    ]
    lines.extend(f'- {check["status"].replace("_", " ")}: {report_prose(check["reason"])}' for check in review["checks"])
    return "\n".join([*lines, "", "## Review actions", "", *[f"- {step}" for step in summary["next_steps"]], ""])


def render_summary(summary, measurements, *, output_dir=None, lesion_comparison=None):
    """Reading order: conclusion, report text, pancreatic lesion comparison, report consistency, other measurements, coverage."""
    if summary["status"] == NOT_ASSESSABLE:
        return render_not_assessable(summary)
    output_dir = Path(output_dir).resolve() if output_dir is not None else None
    status = public_qc_status(summary["status"])
    lines = [f'# Report QC · {summary["case_id"]}', "", f"**{STATUS_LABELS[status]}**", ""]
    reasons = summary["reasons"]
    parts = render_reasons(reasons, output_dir) if reasons else {"conclusion": [], "report_text": [], "images": []}
    conclusion = list(parts["conclusion"])
    if status == "consistent":
        conclusion.extend(["This verdict covers pancreatic lesion presence only; lesion size, location and count are listed for reference.", ""])
    if conclusion or summary["next_steps"]:
        lines.extend(["## Conclusion", "", *conclusion])
        if summary["next_steps"]:
            lines.extend(["**Review actions**", "", *[f"- {report_prose(step)}" for step in summary["next_steps"]], ""])
    if parts["report_text"]:
        lines.extend(["## Report text", "", *parts["report_text"]])
    if lesion_comparison or parts["images"]:
        lines.extend(["## Pancreatic lesion: report vs CT", ""])
        if lesion_comparison:
            lines.extend(render_lesion_comparison(lesion_comparison))
        if parts["images"]:
            lines.extend(parts["images"])
    if summary["consistency_checks"]:
        lines.extend(["## Report consistency", "",
                      *[f'- **{CHECK_LABELS[check["status"]]}**: {report_prose(check["message"])}' for check in summary["consistency_checks"]], ""])
    if measurements:
        lines.extend(render_measurements(measurements))
    coverage = summary["coverage"]
    follow_up = summary["completed_follow_up"]
    total = coverage["attributes_total"]
    failure = summary.get("follow_up_failure")
    if total or follow_up["rounds"] or failure:
        lines.extend(["## Verification coverage", ""])
    if total:
        lines.extend([f'CT evidence was available for {coverage["attributes_measured"]} of {total} reviewed report attributes.', ""])
        if coverage["attributes_supported"] < total:
            lines.extend([f'The available tools cover {coverage["attributes_supported"]} of these attributes.', ""])
    if follow_up["rounds"]:
        rounds = "round" if follow_up["rounds"] == 1 else "rounds"
        details = []
        if follow_up["additional_targets"]:
            labels = ", ".join(target.replace("_", " ") for target in follow_up["additional_targets"])
            details.append(f"added masks for {labels}")
        if follow_up["multi_planar_evidence"]:
            details.append("generated multiplanar views")
        suffix = f" that {' and '.join(details)}" if details else ""
        lines.extend([f'Completed {follow_up["rounds"]} follow-up {rounds}{suffix}.', ""])
    if failure:
        lines.extend([f'A requested follow-up could not be completed (`{failure["code"]}`): {failure["reason"]}', ""])
    return "\n".join(lines)
