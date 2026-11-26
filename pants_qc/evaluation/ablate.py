#!/usr/bin/env python3
"""Compare evidence coverage with and without follow-up, reusing one prediction."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from pants_qc.tools.lesion_analysis.tool import PanTS_Lesion_Analysis_Tool
from pants_qc.pipeline.workflow import run_verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--case-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args(argv)
    source = args.case_result.expanduser().resolve()
    original = json.loads(source.read_text())
    output = (args.output_dir or source.parent / "ablation").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    initial = PanTS_Lesion_Analysis_Tool().execute(
        original["image_path"], original["segmentation"]["mask_files"], str(output / "initial_analysis"),
        spatial_unit_override=original.get("image_metadata", {}).get("spatial_unit_override"),
    )
    policy = json.loads(args.policy.read_text()) if args.policy is not None else None
    summaries = {}
    for name, budget in (("without_follow_up", 0), ("with_follow_up", 1)):
        case = deepcopy(original)
        case["execution_trace"], case["lesion_analysis"] = [], initial
        directory = output / name
        case["output_dir"] = str(directory)
        run_verification(case, directory, policy=policy, follow_up_budget=budget)
        (directory / "result.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        summaries[name] = {"coverage": case["claim_verification"]["coverage"],
                           "model_conflicts": case["claim_verification"]["decision_summary"]["model_conflicts"],
                           "qc_status": case["qc_status"], "tool_calls": len(case["execution_trace"]),
                           "elapsed_seconds": sum(item["elapsed_seconds"] for item in case["execution_trace"])}
    result = {"scope": "evidence_acquisition_only_same_report_and_same_model_prediction", "source": str(source),
              "results": summaries}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
