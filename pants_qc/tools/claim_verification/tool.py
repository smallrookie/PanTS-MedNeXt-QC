"""Measure and link report-to-image evidence without making QC decisions."""

import json
from typing import Literal

from pydantic import BaseModel

from pants_qc.tools.base import BaseTool
from pants_qc.paths import resolve_path
from .comparison import candidate_comparisons, lesion_side_by_side
from .evidence import build_records, coverage, evidence_graph, measurement_rows, request_results


class SliceMapping(BaseModel):
    axis: Literal[0, 1, 2]
    step: Literal[-1, 1]
    offset: int


class VerificationPolicy(BaseModel):
    slice_mapping: SliceMapping | None = None


class PanTS_Claim_Verification_Tool(BaseTool):
    def __init__(self):
        super().__init__(
            tool_name="PanTS_Claim_Verification_Tool", tool_version="2.0.0",
            tool_description="Compute claim measurements, candidate comparisons and explicit slice correspondences for the QC agent.",
            input_types={"report_review": "dict - Required PanTS_Report_Review_Tool output.",
                         "analysis": "dict - Required lesion analysis output, or skipped status.",
                         "output_dir": "str - Required output directory.",
                         "policy": "dict - Optional explicit report slice mapping; default empty.",
                         "decision": "dict - Optional validated agent matches and observations."},
            output_type="dict - Measurement comparisons, verification records, candidate comparisons, coverage and evidence graph.",
            demo_commands=[{"command": 'execution = tool.execute(report_review=report_review, analysis=analysis, output_dir="tmp/verification")',
                            "description": "Link outputs from report review and lesion analysis."}],
        )

    def execute(self, report_review, analysis, output_dir, policy=None, *, decision=None):
        policy = VerificationPolicy.model_validate(policy or {})
        claims = report_review["claims"]
        lesions = {item["lesion_id"]: item for item in analysis["lesions"]}
        decision = decision or {}
        matches = {claim_id: {"status": "matched", **match} for match in decision.get("lesion_matches", ())
                   for claim_id in match["claim_ids"]}
        assessments = {item["verification_id"]: item["observation"] for item in decision.get("comparisons", ())}
        requested = {(key, request["attribute"]) for request in report_review["verification_requests"]
                     if request.get("source") != "report_claim" for key in request["claim_ids"]}
        records = build_records(claims, analysis, lesions, matches, assessments, requested)
        conflicts = [item for item in records if item["model_observation"] == "conflict"]
        presence_conflicts = [item["verification_id"] for item in conflicts if item["attribute"] == "presence"]
        output = resolve_path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        policy_data = policy.model_dump(mode="json")
        result = {
            "status": "success",
            "records": records, "lesion_matches": matches, "request_results": request_results(report_review, records),
            "coverage": coverage(claims, records),
            "candidate_comparisons": candidate_comparisons(claims, analysis, lesions, policy.slice_mapping),
            "measurement_comparisons": measurement_rows(records),
            "lesion_side_by_side": lesion_side_by_side(claims, analysis, lesions),
            "decision_summary": {"model_conflicts": len(conflicts), "presence_conflict_ids": presence_conflicts},
            "evidence_graph": evidence_graph(report_review, claims, analysis, records),
            "policy": policy_data,
            "provenance": {"verifier_version": self.tool_version, "review_engine": report_review["llm_engine"],
                           "analysis_result": analysis["result_path"], "analysis_measurement_definition": analysis["measurement_definition"]},
            "result_path": str(output / "result.json"),
        }
        if "attenuation_definition" in analysis:
            result["provenance"]["analysis_attenuation_definition"] = analysis["attenuation_definition"]
        (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result
