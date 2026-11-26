#!/usr/bin/env python3
"""Load a PanTS case, review its report and segment masks selected for verification."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from pants_qc.config import CLI_DEFAULT_GPU_ID, DEFAULT_LLM_ENGINE, DEFAULT_SEG_TIMEOUT
from pants_qc.paths import DEFAULT_METADATA, ROOT
from pants_qc.progress import reset_reporter, set_reporter
from .inputs import DEFAULT_SHEET, load_case, read_report  # noqa: F401  (read_report is re-exported)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--image-path", "--image_path", required=True, help="A single CT NIfTI file")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA, help="Report Excel workbook path")
    parser.add_argument("--sheet", default=DEFAULT_SHEET, help="Report worksheet name")
    parser.add_argument("--output-dir", "--output_dir", type=Path, help="Directory for all results; defaults to outputs/qc/<case-id> under the workspace")
    parser.add_argument("--llm-engine", default=DEFAULT_LLM_ENGINE, help="LLM engine for report review")
    parser.add_argument("--gpu-id", default=CLI_DEFAULT_GPU_ID, help="Physical GPU index for segmentation")
    parser.add_argument("--seg-timeout", type=int, default=DEFAULT_SEG_TIMEOUT, help="Segmentation timeout in seconds")
    parser.add_argument("--policy", type=Path, help="JSON with explicit report slice mapping")
    parser.add_argument("--follow-up-budget", type=int, default=1, help="Maximum additional evidence acquisition rounds; default 1")
    args = parser.parse_args(argv)

    case = load_case(args.image_path, args.metadata, args.sheet)
    output_dir = (args.output_dir or ROOT / "outputs/qc" / case["case_id"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    case["output_dir"] = str(output_dir)
    from .workflow import run_case

    policy = json.loads(args.policy.read_text()) if args.policy is not None else None
    start = perf_counter()
    token = set_reporter(lambda stage: print(f"[{perf_counter() - start:6.1f} s] {stage}", file=sys.stderr, flush=True))
    try:
        run_case(case, output_dir, args.llm_engine, args.gpu_id, args.seg_timeout, policy, args.follow_up_budget)
    finally:
        reset_reporter(token)
    print(f"[{perf_counter() - start:6.1f} s] done: {case['qc_status'].replace('_', ' ')}", file=sys.stderr, flush=True)
    payload = json.dumps(case, ensure_ascii=False, indent=2)
    (output_dir / "result.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
