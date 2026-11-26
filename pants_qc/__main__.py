"""Run report QC with ``python -m pants_qc`` or ``python pants_qc``."""

if not __package__:
    # Directory/script execution puts pants_qc itself, rather than its parent,
    # on sys.path. Bootstrap the source package before using absolute imports.
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pants_qc.pipeline.run import main


if __name__ == "__main__":
    raise SystemExit(main())
