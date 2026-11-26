"""Conditions that stop evidence acquisition while leaving the case reviewable."""

# Failures that may disappear on a rerun (GPU memory, node load); batch QC retries these before giving up.
TRANSIENT_CODES = frozenset({"segmentation_failed", "segmentation_timeout"})


class EvidenceUnavailable(ValueError):
    """CT evidence cannot be produced for a known reason; ``code`` is stable, ``reason`` is for people."""

    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code
        self.reason = reason
