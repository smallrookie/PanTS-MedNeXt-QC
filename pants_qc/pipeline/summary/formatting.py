"""Value and prose formatting shared by the Markdown renderers."""

import re

REGION_LABELS = {"pancreas_head": "head", "pancreas_body": "body", "pancreas_tail": "tail", "outside_subregions": "outside"}


def format_value(value):
    if value is None:
        return "Not available"
    if isinstance(value, list):
        return " × ".join(format_value(item) for item in value)
    return f"{value:.2f}"


def report_prose(text):
    text = re.sub(r"(?<=\d)–(?=[+−-]?\d)", " to ", text)
    text = re.sub(r"(?<=\w)–(?=\w)", "-", text)
    return re.sub(r"[ \t]*[–—―]+[ \t]*", ", ", text)


def format_regions(fractions):
    if not fractions:
        return "Not available"
    parts = [f"{REGION_LABELS.get(name, name)} {value:.0%}" for name, value in fractions.items() if value]
    return ", ".join(parts) or "Not available"

