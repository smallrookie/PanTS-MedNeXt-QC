"""Conclusion, report text and evidence images of the QC summary."""

from pathlib import Path

from .common import structure_label
from .formatting import report_prose


def render_image_previews(images, output_dir):
    candidates = {}
    for image in images:
        candidate, _, view = image["label"].rpartition(".")
        path = Path(image["path"])
        if output_dir is not None and path.is_relative_to(output_dir):
            path = path.relative_to(output_dir)
        candidates.setdefault(candidate, []).append((view.capitalize(), path.as_posix()))

    lines = []
    for candidate, views in candidates.items():
        if candidate:
            label = candidate.removeprefix("lesion_") if candidate.startswith("lesion_") else None
            label = f"Candidate {label}" if label else candidate.replace("_", " ").capitalize()
            lines.extend([f"  **{label}**", ""])
        captions = " | ".join(view for view, _ in views)
        separator = " | ".join(":---:" for _ in views)
        previews = " | ".join(f"[![{view}](<{path}>)](<{path}>)" for view, path in views)
        lines.extend([f"  | {captions} |", f"  | {separator} |", f"  | {previews} |", ""])
    return lines


def render_reasons(reasons, output_dir):
    """Split the agent's reasons into reading-order parts: rationale, report text and evidence images."""
    impression = next((reason for reason in reasons if reason["code"] == "impression_review"), None)
    agent = [reason for reason in reasons if reason["code"] != "impression_review"]
    conclusion = []
    for reason in agent:
        conclusion.extend([report_prose(reason["message"]), ""])
    if impression is not None and impression["message"]:
        conclusion.extend([report_prose(impression["message"]), ""])

    report_text = []
    full_impression = ""
    if impression is not None:
        text = impression["impression_text"]
        full_impression = " ".join((text or "").split())
        report_text.extend(["**Impression**", ""])
        if text:
            report_text.extend(["> " + text.replace("\n", "\n> "), ""])
        else:
            report_text.extend(["The full Impression text is unavailable." if text is None else "The report has no Impression text.", ""])
    excerpts = {}
    for reason in agent:
        for source in reason["source_statements"]:
            excerpt = " ".join(source["text"].split())
            if source["section"] == "impression" and excerpt and excerpt in full_impression:
                continue
            excerpts.setdefault((source["section"], source["text"]), []).append(structure_label(source))
    for (section, text), structures in excerpts.items():
        label = f"**{section.capitalize()} · " + ", ".join(dict.fromkeys(structures)) + "**"
        report_text.extend([label, "", "> " + text.replace("\n", "\n> "), ""])

    images = [image for reason in agent for image in reason["evidence_images"]]
    return {"conclusion": conclusion, "report_text": report_text, "images": render_image_previews(images, output_dir)}
