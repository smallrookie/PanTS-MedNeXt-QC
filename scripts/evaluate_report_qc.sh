#!/usr/bin/env bash
# Run case-level report QC and score pancreatic tumor presence alerts.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON_BIN:-python}" -m pants_qc.evaluation.image_te_qc "$@"
