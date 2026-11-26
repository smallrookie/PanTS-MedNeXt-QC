"""Explicit tool cards and constructors for the pancreatic report QC task."""

from importlib import import_module


TOOL_MODULES = {
    "PanTS_Report_Review_Tool": "report_review",
    "PanTS_Seg_Tool": "segmentation",
    "PanTS_Lesion_Analysis_Tool": "lesion_analysis",
    "PanTS_Claim_Verification_Tool": "claim_verification",
    "PanTS_QC_Decision_Tool": "qc_decision",
}


def create_tool(name, **kwargs):
    """Construct a registered tool without executing it or starting a model server."""
    module = import_module(f"pants_qc.tools.{TOOL_MODULES[name]}.tool")
    return getattr(module, name)(**kwargs)


def get_tool_cards(names=None):
    """Return tool metadata for an LLM; no inference or tool execution occurs."""
    return {name: create_tool(name).get_metadata() for name in (TOOL_MODULES if names is None else names)}
