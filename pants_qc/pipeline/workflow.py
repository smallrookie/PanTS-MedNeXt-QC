"""Run the report QC agent and its tools for one case."""

import json
import subprocess
from pathlib import Path
from time import perf_counter

from pants_qc.config import DEFAULT_GPU_ID, DEFAULT_SEG_TIMEOUT
from pants_qc.errors import EvidenceUnavailable
from pants_qc.progress import TOOL_STAGES, report, scope
from pants_qc.status import NOT_ASSESSABLE
from pants_qc.tools.catalog import create_tool
from pants_qc.tools.segmentation.masks import export_masks
from pants_qc.targets import mask_dependencies, with_lesion_localization
from .summary import build_summary, render_summary


def invoke(case, name, *, tool_options=None, **kwargs):
    report(TOOL_STAGES.get(name, name))
    tool = create_tool(name, **(tool_options or {}))
    start = perf_counter()
    try:
        result = tool.execute(**kwargs)
    except Exception as error:
        case["execution_trace"].append({"tool": name, "elapsed_seconds": perf_counter() - start, "status": "error",
                                        "error": f"{type(error).__name__}: {error}"})
        raise
    case["execution_trace"].append({"tool": name, "elapsed_seconds": perf_counter() - start, "status": result["status"]})
    return result


def segment(case, directory, targets, gpu_id, seg_timeout):
    log = Path(directory) / "run.log"
    try:
        return invoke(
            case, "PanTS_Seg_Tool", tool_options={"timeout": seg_timeout},
            image_path=case["image_path"], targets=targets, gpu_id=gpu_id, output_dir=str(directory),
        )
    except (subprocess.TimeoutExpired, TimeoutError) as error:
        raise EvidenceUnavailable("segmentation_timeout", f"Segmentation did not finish within {seg_timeout} s; see {log}.") from error
    except (subprocess.CalledProcessError, OSError) as error:
        raise EvidenceUnavailable("segmentation_failed", f"Segmentation failed ({error}); see {log}.") from error


def analyze_masks(case, directory, masks, *, multi_planar=False):
    return invoke(
        case, "PanTS_Lesion_Analysis_Tool", image_path=case["image_path"],
        mask_files=masks, output_dir=str(directory), multi_planar=multi_planar,
        spatial_unit_override=case.get("image_metadata", {}).get("spatial_unit_override"),
    )


def acquire_masks(case, directory, targets, gpu_id, seg_timeout):
    if case["segmentation"]["status"] == "skipped":
        case["segmentation"] = segment(case, directory, targets, gpu_id, seg_timeout)
        return case["segmentation"]["mask_files"]
    prediction = Path(case["segmentation"]["raw_prediction_file"])
    dataset = json.loads((prediction.parent / "dataset.json").read_text())
    definitions = {target: dataset["labels"][target] for target in targets}
    start = perf_counter()
    masks = export_masks(prediction, directory, definitions)
    case["execution_trace"].append({
        "tool": "export_masks_from_existing_prediction", "elapsed_seconds": perf_counter() - start,
        "status": "success", "targets": targets, "source_prediction": str(prediction),
    })
    return masks


def write_summary(case, output_dir):
    case["summary"] = build_summary(case)
    comparisons = [] if case["qc_status"] == NOT_ASSESSABLE else case["claim_verification"]["measurement_comparisons"]
    side_by_side = {} if case["qc_status"] == NOT_ASSESSABLE else case["claim_verification"].get("lesion_side_by_side")
    (output_dir / "summary.md").write_text(
        render_summary(case["summary"], comparisons, output_dir=output_dir, lesion_comparison=side_by_side), encoding="utf-8",
    )


def finish_not_assessable(case, output_dir, error, stage):
    """Close a case whose CT evidence could not be produced; the report review stays available."""
    case["qc_status"] = NOT_ASSESSABLE
    case["qc_not_assessable"] = {"code": error.code, "stage": stage, "reason": error.reason}
    case["follow_up_rounds"] = []
    write_summary(case, output_dir)
    return case


def verify_claims(case, directory, policy, decision=None):
    return invoke(
        case, "PanTS_Claim_Verification_Tool", report_review=case["report_review"], decision=decision,
        analysis=case["lesion_analysis"], output_dir=str(directory / "claim_verification"), policy=policy,
    )


def decide(case, evidence, remaining, rounds):
    decision = invoke(
        case, "PanTS_QC_Decision_Tool", tool_options={"model_string": case["report_review"]["llm_engine"]},
        report=case["report"], report_review=case["report_review"], analysis=case["lesion_analysis"],
        verification=evidence, follow_up_remaining=remaining,
        follow_up_history=[round_["actions"] for round_ in rounds],
    )
    return decision, {action["action"]: action for action in decision["follow_up_requests"]}


def run_follow_up(case, actions, directory, masks, multi_planar, gpu_id, seg_timeout):
    """Acquire the requested evidence and re-run lesion analysis; return the updated state."""
    acquired = {}
    if "acquire_masks" in actions:
        targets = [target for target in mask_dependencies(actions["acquire_masks"]["targets"]) if target not in masks]
        acquired = acquire_masks(case, directory / "segmentation", targets, gpu_id, seg_timeout)
        actions["acquire_masks"] = {**actions["acquire_masks"], "targets": targets}
        masks.update(acquired)
    multi_planar = multi_planar or "multi_planar_evidence" in actions
    case["lesion_analysis"] = analyze_masks(case, directory / "lesion_analysis", masks, multi_planar=multi_planar)
    return acquired, multi_planar


def omission_record(case, decision):
    """Summarize the pancreatic lesion omission check, or None when it does not apply."""
    report_review = case["report_review"]
    if not (report_review.get("pancreatic_presence_check") or decision["presence_omission_alert"] is not None):
        return None
    analysis = case["lesion_analysis"]
    return {
        "basis": report_review.get("pancreatic_presence_check"),
        "alert": decision["presence_omission_alert"],
        "candidate_count": analysis["lesion_detection"]["candidate_count"],
        "analysis_result_path": analysis["result_path"],
        "evidence_slices": {lesion["lesion_id"]: lesion["evidence_slices"] for lesion in analysis["lesions"]},
    }


def run_verification(case, output_dir, gpu_id=DEFAULT_GPU_ID, seg_timeout=DEFAULT_SEG_TIMEOUT, policy=None, follow_up_budget=1):
    """Continue from an existing review, segmentation and analysis without rerunning them."""
    if follow_up_budget < 0:
        raise ValueError("The follow-up budget must be nonnegative.")
    case.setdefault("execution_trace", [])
    case.pop("follow_up_failure", None)

    directory = output_dir
    evidence = verify_claims(case, directory, policy)
    masks = dict(case["segmentation"]["mask_files"])
    rounds = []
    failure = None
    multi_planar = any("coronal" in lesion["evidence_slices"] for lesion in case["lesion_analysis"]["lesions"])
    for index in range(follow_up_budget + 1):
        remaining = follow_up_budget - index
        decision, actions = decide(case, evidence, remaining, rounds)
        if not actions or remaining == 0:
            break
        follow_up_directory = output_dir / f"follow_up_{index + 1}"
        with scope(f"follow-up {index + 1}"):
            try:
                acquired, multi_planar = run_follow_up(case, actions, follow_up_directory, masks, multi_planar, gpu_id, seg_timeout)
            except EvidenceUnavailable as error:
                # Keep the evidence already gathered; the requested actions are reported as failed with the reason.
                failure = {"code": error.code, "stage": "follow_up", "reason": error.reason}
                break
            directory = follow_up_directory
            previous = evidence["result_path"]
            evidence = verify_claims(case, directory, policy)
        rounds.append({"round": index + 1, "actions": [{**action, "status": "completed"} for action in actions.values()], "acquired_masks": acquired,
                       "previous_verification": previous, "result_path": evidence["result_path"]})

    # Actions still pending after the loop were not run: the budget is exhausted or the follow-up failed.
    final = verify_claims(case, directory, policy, decision) if decision["lesion_matches"] or decision["comparisons"] else evidence
    pending = {"status": "failed", "reason": failure["reason"]} if failure else {"status": "budget_exhausted"}
    final["follow_up_requests"] = [{**action, **pending} for action in actions.values()]
    if failure:
        case["follow_up_failure"] = failure
    Path(final["result_path"]).write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    case["claim_verification"] = final
    case["follow_up_rounds"] = rounds
    case["qc_decision"] = decision
    case["qc_status"] = decision["qc_status"]
    case.pop("pancreatic_lesion_omission", None)
    if (omission := omission_record(case, decision)) is not None:
        case["pancreatic_lesion_omission"] = omission
    write_summary(case, output_dir)
    return case


def review_case(case, llm_engine):
    """Review a report and prepare its image verification plan."""
    case["execution_trace"] = []
    case["report_review"] = invoke(
        case, "PanTS_Report_Review_Tool", tool_options={"model_string": llm_engine}, report=case["report"],
    )


def run_reviewed_case(case, output_dir, gpu_id=DEFAULT_GPU_ID, seg_timeout=DEFAULT_SEG_TIMEOUT, policy=None, follow_up_budget=1, *,
                      additional_targets=()):
    """Acquire image evidence and verify claims after report review."""
    targets = with_lesion_localization((*case["report_review"]["segmentation_targets"], *additional_targets))
    if targets:
        stage = "segmentation"
        try:
            case["segmentation"] = segment(case, output_dir / "segmentation", targets, gpu_id, seg_timeout)
            stage = "lesion_analysis"
            case["lesion_analysis"] = analyze_masks(case, output_dir / "lesion_analysis", case["segmentation"]["mask_files"])
        except EvidenceUnavailable as error:
            case.setdefault("segmentation", {"status": "failed", "selected_targets": targets, "mask_files": {}, "reason": error.reason})
            if stage == "lesion_analysis":
                case["lesion_analysis"] = {"status": "failed", "reason": error.reason}
            return finish_not_assessable(case, output_dir, error, stage)
    else:
        case["segmentation"] = {"status": "skipped", "selected_targets": [], "mask_files": {}}
        case["lesion_analysis"] = {
            "status": "skipped", "mask_measurements": {}, "lesions": [],
            "lesion_detection": {"status": "not_requested", "candidate_count": None},
            "result_path": None, "measurement_definition": None,
        }
    return run_verification(case, output_dir, gpu_id, seg_timeout, policy, follow_up_budget)


def run_case(case, output_dir, llm_engine, gpu_id=DEFAULT_GPU_ID, seg_timeout=DEFAULT_SEG_TIMEOUT, policy=None, follow_up_budget=1):
    """Execute the LLM's report verification plan for a single case."""
    review_case(case, llm_engine)
    return run_reviewed_case(case, output_dir, gpu_id, seg_timeout, policy, follow_up_budget)
