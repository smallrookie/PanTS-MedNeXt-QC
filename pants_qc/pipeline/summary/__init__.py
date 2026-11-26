"""Generate a readable QC explanation from existing structured evidence."""

from .build import build_summary
from .render import render_summary

__all__ = ["build_summary", "render_summary"]
