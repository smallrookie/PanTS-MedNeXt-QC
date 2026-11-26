"""Markdown tables: organ measurements and the lesion report-vs-CT comparison."""

from .common import MEASUREMENT_LABELS, MEASUREMENT_NOTE, structure_label
from .formatting import REGION_LABELS, format_regions, format_value


def render_measurements(measurements):
    lines = ["## Measurement comparison", "",
             "| Structure | Measurement | Unit | Report | CT segmentation | Difference |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for row in measurements:
        attribute = row["attribute"]
        target = structure_label(row)
        measurement = MEASUREMENT_LABELS.get(attribute, attribute.replace("_", " ").capitalize())
        model_value = format_value(row["model_value"])
        report_value = format_value(row["report_value"])
        if attribute == "mean_hu":
            if row.get("model_hu_sd") is not None:
                model_value += f' ± {format_value(row["model_hu_sd"])}'
            if row.get("report_hu_plus_minus") is not None:
                report_value += f' ± {format_value(row["report_hu_plus_minus"])}'
                if kind := row.get("report_hu_spread_kind"):
                    report_value += f" ({kind.upper()})"
        difference = format_value(row["difference"])
        lines.append(f'| {target} | {measurement} | {row["unit"]} | {report_value} | {model_value} | {difference} |')
    lines.extend(["", MEASUREMENT_NOTE, ""])
    hu_rows = [row for row in measurements if row["attribute"] == "mean_hu"]
    if hu_rows:
        lines.extend(["CT attenuation is shown as mean ± standard deviation across mask voxels when available. HU differences compare means.", "",
                      "Confirm the CT series, contrast phase, and measurement region used for the reported HU values."
                      + (" Confirm what the report's ± values denote."
                         if any(row.get("report_hu_plus_minus") is not None and not row.get("report_hu_spread_kind") for row in hu_rows) else ""),
                      ""])
    return lines


def observed_location(location):
    text = format_regions(location.get("overlap_fractions"))
    if text == "Not available" and location.get("nearest_region_fractions"):
        return f'nearest subregion: {format_regions(location["nearest_region_fractions"])}'
    centroid = location.get("centroid_region")
    return f"{text} (centroid nearest: {REGION_LABELS.get(centroid, centroid)})" if centroid and text != "Not available" else text


def reported_presence(table):
    if table["reported_present"] is False:
        return "No lesion"
    if table["reported_present"] is None:
        return "Not stated"
    count = table.get("reported_count")
    return f"Lesion present ({count})" if count else "Lesion present"


def render_lesion_comparison(tables):
    """List the reported lesion statement beside each CT candidate, without a verdict."""
    lines = ["Reported values and CT candidates are listed for reference only. Size, location and count do not enter the verdict, and whether a candidate is the reported lesion is not confirmed.", ""]
    for table in tables.values():
        quote = " ".join(table["source_text"].split())
        lines.extend([f'**Report ({table["section"].capitalize()}):** "{quote}"', ""])
        if not table["candidates"]:
            lines.extend(["CT segmentation found no lesion candidate. A reported lesion may have been missed.", ""])
        for candidate, row in table["candidates"].items():
            lines.extend([f"| Item | Report | CT {candidate} |", "| --- | --- | --- |",
                          f"| Presence | {reported_presence(table)} | Candidate segmented |"])
            reported = ", ".join(REGION_LABELS.get(name, name) for name in row["location"]["reported"] or []) or "Not stated"
            lines.append(f'| Location (overlap with pancreatic subregions) | {reported} | {observed_location(row["location"])} |')
            lines.append(f'| Size (mm) | {format_value(row["size_mm"]["reported"])} | {format_value(row["size_mm"]["observed"])} |')
            lines.append(f'| Volume (cc) | {format_value(row["volume_cc"]["reported"])} | {format_value(row["volume_cc"]["observed"])} |')
            lines.append(f'| Mean attenuation (HU) | {format_value(row["mean_hu"]["reported"])} | {format_value(row["mean_hu"]["observed"])} |')
            lines.append("")
    return lines

