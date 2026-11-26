#!/usr/bin/env python3
"""Evaluate report review dispositions on controlled synthetic examples."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from pants_qc.config import DEFAULT_LLM_ENGINE
from pants_qc.paths import ROOT
from pants_qc.tools.report_review.tool import PanTS_Report_Review_Tool


def summarize(results):
    total = len(results)
    covered = [item for item in results if item["predicted_status"] in ("consistent", "inconsistent")]
    true_errors = [item for item in results if item["expected_status"] == "inconsistent"]
    controls = [item for item in results if item["expected_status"] == "consistent"]
    return {
        "examples": total,
        "disposition_accuracy": sum(item["predicted_status"] == item["expected_status"] for item in results) / total if total else None,
        "decision_coverage": len(covered) / total if total else None,
        "selective_error_rate": sum(item["predicted_status"] != item["expected_status"] for item in covered) / len(covered) if covered else None,
        "error_recall": sum(item["predicted_status"] == "inconsistent" for item in true_errors) / len(true_errors) if true_errors else None,
        "control_false_alarm_rate": sum(item["predicted_status"] == "inconsistent" for item in controls) / len(controls) if controls else None,
        "needs_review_count": sum(item["predicted_status"] == "needs_review" for item in results),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("benchmark.json"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/evaluation")
    parser.add_argument("--llm-engine", default=DEFAULT_LLM_ENGINE)
    parser.add_argument("--limit", type=int, help="Evaluate the first N examples")
    args = parser.parse_args(argv)
    examples = json.loads(args.dataset.read_text())
    if args.limit is not None:
        examples = examples[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tool = PanTS_Report_Review_Tool(model_string=args.llm_engine)
    results = []
    for example in examples:
        start = perf_counter()
        result = tool.execute({"text": f'FINDINGS:\n{example["findings"]}\nIMPRESSION:\n{example["impression"]}',
                               "source": {"type": "controlled_synthetic_example", "id": example["id"]}})
        (args.output_dir / f'{example["id"]}.json').write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        results.append({"id": example["id"], "error_type": example["error_type"], "expected_status": example["expected_status"],
                        "predicted_status": result["review_status"], "elapsed_seconds": perf_counter() - start})
    output = {"scope": "synthetic_report_internal_consistency_only", "llm_engine": args.llm_engine,
              "results": results, "metrics": summarize(results)}
    payload = json.dumps(output, indent=2) + "\n"
    (args.output_dir / "result.json").write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
