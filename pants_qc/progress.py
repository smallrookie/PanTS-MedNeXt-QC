"""Stage reporting for long runs: a front end installs a reporter, workflow code only reports stage names."""

from contextlib import contextmanager
from contextvars import ContextVar

_reporter = ContextVar("pants_qc_reporter", default=None)
_prefix = ContextVar("pants_qc_stage_prefix", default="")

TOOL_STAGES = {
    "PanTS_Report_Review_Tool": "reviewing report",
    "PanTS_Seg_Tool": "segmenting",
    "PanTS_Lesion_Analysis_Tool": "analyzing lesions",
    "PanTS_Claim_Verification_Tool": "verifying claims",
    "PanTS_QC_Decision_Tool": "deciding",
}


def set_reporter(reporter):
    """Install a callable that receives stage names in the current thread; returns a token for reset_reporter."""
    return _reporter.set(reporter)


def reset_reporter(token):
    _reporter.reset(token)


def report(stage):
    reporter = _reporter.get()
    if reporter is not None:
        prefix = _prefix.get()
        reporter(f"{prefix}: {stage}" if prefix else stage)


@contextmanager
def scope(prefix):
    """Prefix every stage reported inside the block, e.g. with the follow-up round."""
    token = _prefix.set(prefix)
    try:
        yield
    finally:
        _prefix.reset(token)
