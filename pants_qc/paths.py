"""Workspace resources shared by the QC application and segmentation worker."""

import os
from pathlib import Path


ROOT = Path(os.environ.get("PANTS_QC_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
DEFAULT_METADATA = ROOT / "data/reports/metadata.xlsx"
MODEL_DIR = ROOT / "models/MedNeXtLK3"
VENDOR_DIR = ROOT / "third_party/nnunet_pants"


def case_id_from_image(image_path):
    """PanTS case ID: the parent folder for ``ct.nii.gz``, otherwise the file name without ``_0000``."""
    image_path = Path(image_path)
    stem = image_path.name.removesuffix(".gz").removesuffix(".nii")
    return image_path.parent.name if stem == "ct" else stem.removesuffix("_0000")


def resolve_path(path):
    """Resolve tool paths relative to the workspace, preserving absolute paths."""
    return (ROOT / Path(path).expanduser()).resolve()
