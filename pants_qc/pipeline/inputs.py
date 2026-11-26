"""Read case headers and report metadata for single-case and batch QC."""

from ast import literal_eval
from contextlib import closing, contextmanager
from pathlib import Path

import nibabel as nib
import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from pants_qc.paths import DEFAULT_METADATA, case_id_from_image

DEFAULT_SHEET = "PanTS_metadata"


@contextmanager
def metadata_rows(path, sheet_name, *columns, optional=()):
    """Read named columns and keep worksheet row and column indices for citations."""
    with closing(load_workbook(path, read_only=True, data_only=True)) as workbook:
        rows = workbook[sheet_name].iter_rows(values_only=True)
        heading = next(rows)
        absent = [column for column in columns if column not in heading]
        if absent:
            raise KeyError(f"Worksheet {sheet_name!r} in {path} has no column {absent}; found {[h for h in heading if h]}.")
        indices = tuple(heading.index(column) for column in columns) + tuple(
            heading.index(column) if column in heading else None for column in optional
        )
        yield indices, (
            (number, tuple(row[index] if index is not None else None for index in indices))
            for number, row in enumerate(rows, start=2)
        )


def read_report(metadata_path, case_id, sheet_name=DEFAULT_SHEET):
    """Find the first report by exact PanTS ID, preserving its text and source."""
    metadata_path = Path(metadata_path).expanduser().resolve()
    with metadata_rows(metadata_path, sheet_name, "PanTS ID", "structured report", optional=("spacing",)) as ((_, column, _), rows):
        found = next(((number, text, spacing) for number, (key, text, spacing) in rows if key == case_id), None)
    if found is None:
        raise LookupError(f"No report for case {case_id!r} in sheet {sheet_name!r} of {metadata_path}.")
    number, text, spacing = found
    return parse_report(text, metadata_path, sheet_name, number, column, spacing=spacing)


def parse_report(raw_text, metadata_path, sheet_name, row_number, report_column, *, spacing=None):
    text = raw_text.replace("_x000D_", "\r").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    source = {
        "path": str(metadata_path), "sheet": sheet_name, "row": row_number,
        "column": "structured report", "cell": f"{get_column_letter(report_column + 1)}{row_number}",
    }
    if spacing is not None:
        source["voxel_spacing_mm"] = spacing
    return {
        "raw_text": raw_text,
        "text": text,
        "source": source,
    }


def matches_workbook_spacing(affine, spacing):
    if spacing is None:
        return False
    try:
        values = literal_eval(spacing) if isinstance(spacing, str) else spacing
        expected = np.asarray(values, dtype=float)
    except (SyntaxError, TypeError, ValueError):
        return False
    return (expected.shape == (3,) and np.all(expected > 0) and
            np.allclose(expected, nib.affines.voxel_sizes(affine), rtol=1e-5, atol=1e-5))


def load_case(image_path, metadata_path=DEFAULT_METADATA, sheet_name=DEFAULT_SHEET, *, report=None):
    """Build task input from the NIfTI header without loading the voxel array."""
    image_path = Path(image_path).expanduser().resolve()
    case_id = case_id_from_image(image_path)
    image = nib.load(image_path)
    report = read_report(metadata_path, case_id, sheet_name) if report is None else report
    unit = image.header.get_xyzt_units()[0]
    image_metadata = {
        "shape": list(image.shape),
        "spacing": [float(value) for value in image.header.get_zooms()],
        "spatial_unit": unit,
        "axis_codes": list(nib.aff2axcodes(image.affine)),
        "affine": image.affine.tolist(),
    }
    if unit == "unknown" and matches_workbook_spacing(image.affine, report["source"].get("voxel_spacing_mm")):
        image_metadata.update(spatial_unit_override="mm", spatial_unit_source="workbook_spacing")

    return {
        "case_id": case_id,
        "image_path": str(image_path),
        "image_metadata": image_metadata,
        "report": report,
    }

