"""Build the structured QC summary from existing evidence."""

from pants_qc.status import NOT_ASSESSABLE

from .common import image_links, impression_text, summary_fields


NOT_ASSESSABLE_STEPS = {
    "unknown_spatial_unit": "Set the spatial unit in the CT NIfTI header, or add the voxel spacing to the report workbook so it can be matched, then rerun the QC.",
    "mask_grid_mismatch": "Check that the segmentation masks were produced from this CT, then rerun the QC.",
    "segmentation_failed": "Inspect the segmentation log named above, then rerun the QC.",
    "segmentation_timeout": "Rerun the QC with a longer segmentation timeout, or check GPU availability.",
}


def agent_summary(case, decision):
    review = case["report_review"]
    assessment = review.get("impression_assessment") or {}
    claims = {claim["id"]: claim for claim in review["claims"]}
    lesions = {lesion["lesion_id"]: lesion for lesion in case["lesion_analysis"]["lesions"]}
    records = case["claim_verification"]["records"]
    return {
        **summary_fields(case), "overview": decision["reason"], "next_steps": decision["review_actions"],
        "reasons": [
            {"code": "impression_review", "message": "", "impression_text": impression_text(case["report"], review),
             "conclusion": assessment.get("pancreatic_tumor"), "addresses_pancreas": assessment.get("impression_addresses_pancreas"),
             "source_statements": [], "evidence_images": []},
            {"code": "agent_decision", "message": decision["reason"],
             "source_statements": [
                 {"claim_id": key, "section": claims[key]["section"], "text": claims[key]["source_text"],
                  "target": claims[key]["target"], "subject_type": claims[key]["subject_type"]}
                 for key in dict.fromkeys(decision["claim_ids"])
             ],
             "evidence_images": image_links({key: lesions[key]["evidence_slices"] for key in decision["candidate_ids"]})},
        ],
        "consistency_checks": [{"status": check["status"], "message": check["reason"]} for check in review["checks"]
                               if check["status"] != "consistent" and check.get("kind") != "extraction"],
        "counts": {
            "potential_model_conflicts": sum(record["model_observation"] == "conflict" for record in records),
            "internal_inconsistent_checks": sum(check["status"] == "inconsistent" for check in review["checks"]),
            "internal_unresolved_checks": sum(check["status"] == "needs_review" for check in review["checks"]),
            "unsupported_checks": sum(record["status"] == "unsupported" for record in records),
            "unmeasured_checks": sum(record["status"] in ("not_verified", "unmatched") for record in records),
        },
    }


def not_assessable_summary(case):
    """Summary of a case whose CT evidence could not be produced; only the report's own review is available."""
    info = case["qc_not_assessable"]
    review = case["report_review"]
    steps = ["Compare the pancreatic findings with the CT manually; this report was not checked against image evidence."]
    if info["code"] in NOT_ASSESSABLE_STEPS:
        steps.append(NOT_ASSESSABLE_STEPS[info["code"]])
    return {
        "case_id": case["case_id"], "status": "not_assessable", "not_assessable": info,
        "overview": info["reason"], "next_steps": steps, "reasons": [],
        "report_review": {
            "status": review["review_status"],
            "checks": [{"status": check["status"], "reason": check["reason"]} for check in review["checks"]
                       if check["status"] != "consistent"],
        },
    }


def build_summary(case):
    if case["qc_status"] == NOT_ASSESSABLE:
        return not_assessable_summary(case)
    decision = case.get("qc_decision")
    if not decision or "review_actions" not in decision:
        raise ValueError("A QC summary needs the agent decision with its review actions.")
    return agent_summary(case, decision)
