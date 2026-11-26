"""Case-level QC statuses."""

NOT_ASSESSABLE = "not_assessable"


def public_qc_status(status):
    """Use the current case verdicts when presenting new or saved results."""
    return status if status in ("consistent", NOT_ASSESSABLE) else "needs_review"
