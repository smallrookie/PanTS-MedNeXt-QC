"""Case-level QC decision and validation of the LLM's evidence citations."""

from pants_qc.config import DEFAULT_LLM_ENGINE
from pants_qc.llm.structured import structured_generate
from pants_qc.tools.base import BaseTool
from pants_qc.tools.report_review.prompts import DECISION_INSTRUCTIONS
from pants_qc.tools.report_review.schemas import QCDecision, SegmentationTarget


class PanTS_QC_Decision_Tool(BaseTool):
    require_llm_engine = True

    def __init__(self, model_string=DEFAULT_LLM_ENGINE):
        super().__init__(
            tool_name="PanTS_QC_Decision_Tool", tool_version="2.0.4", model_string=model_string,
            tool_description="Assess case evidence, select lesion associations and follow-up actions, and give the QC verdict.",
            input_types={"report": "dict - Source report.", "report_review": "dict - Agent report review and plan.",
                         "analysis": "dict - Segmentation and lesion analysis.", "verification": "dict - Claim evidence.",
                         "follow_up_remaining": "int - Additional evidence acquisition rounds available.",
                         "follow_up_history": "list - Completed follow-up actions."},
            output_type="dict - Case verdict, reasons, cited evidence, lesion associations, alerts and follow-up requests.",
        )

    def execute(self, report, report_review, analysis, verification, follow_up_remaining, follow_up_history=()):
        claims = {claim["id"] for claim in report_review["claims"]}
        lesions = {lesion["lesion_id"] for lesion in analysis["lesions"]}
        records = {record["verification_id"]: record for record in verification["records"]}
        missing_targets = [target.value for target in SegmentationTarget
                           if target.value not in analysis["mask_measurements"]]
        schema = QCDecision.model_json_schema()
        if records:
            schema["$defs"]["ImageComparison"]["properties"]["verification_id"]["enum"] = sorted(records)
        else:
            schema["properties"]["comparisons"]["maxItems"] = 0

        def validate(decision):
            self.validate_decision(decision, claims, lesions, records, verification["candidate_comparisons"], missing_targets)

        decision = structured_generate(self.model_string, "pants_qc_decision", QCDecision, {
            "report": report["text"],
            "report_review": {key: report_review.get(key) for key in (
                "pancreatic_presence_check", "impression_assessment", "review_status", "checks", "claims",
                "matches", "missing_sections", "size_comparisons",
            )},
            "segmentation": analysis["lesion_detection"],
            "candidates": [{**{key: value for key, value in lesion.items() if key not in ("evidence_slice", "evidence_slices")},
                            "available_views": list(lesion["evidence_slices"])} for lesion in analysis["lesions"]],
            "verification": {
                "records": [{key: value for key, value in record.items() if key not in ("source_text", "evidence_slices")}
                            for record in verification["records"]],
                "candidate_comparisons": verification["candidate_comparisons"],
                "lesion_side_by_side": verification.get("lesion_side_by_side", {}),
                "measurement_definition": analysis["measurement_definition"],
            },
            "follow_up_remaining": follow_up_remaining,
            "follow_up_history": follow_up_history,
            "available_mask_targets": missing_targets,
        }, DECISION_INSTRUCTIONS, max_tokens=8000, schema=schema, validate=validate)
        return {"status": "success", "tool_version": self.tool_version, **decision.model_dump(mode="json")}

    @staticmethod
    def validate_decision(decision, claims, lesions, records, candidate_comparisons, missing_targets):
        if set(decision.claim_ids) - claims or set(decision.candidate_ids) - lesions:
            raise ValueError("The QC decision refers to unavailable report claims or image candidates.")
        matched_claims = {key: match.lesion_id for match in decision.lesion_matches for key in match.claim_ids}
        matched_lesions = [match.lesion_id for match in decision.lesion_matches]
        if (matched_claims.keys() - candidate_comparisons.keys() or set(matched_lesions) - lesions
                or len(matched_claims) != sum(len(match.claim_ids) for match in decision.lesion_matches)
                or len(set(matched_lesions)) != len(matched_lesions)):
            raise ValueError("The QC decision contains an invalid or duplicate lesion association.")
        comparisons = {}
        for comparison in decision.comparisons:
            identifier = comparison.verification_id
            if identifier not in records:
                raise ValueError(f"Unknown verification ID {identifier!r}. Copy an ID from verification.records or omit the comparison.")
            if identifier in comparisons and comparisons[identifier].observation != comparison.observation:
                raise ValueError(f"Conflicting observations for verification ID {identifier!r}. Return one observation for it.")
            comparisons[identifier] = comparison
        decision.comparisons = list(comparisons.values())
        for comparison in decision.comparisons:
            if comparison.observation == "unknown":
                continue
            record = records[comparison.verification_id]
            claim_id = record["claim_id"]
            candidate_id = matched_claims.get(claim_id)
            if record["status"] == "unmatched" and candidate_id:
                record = candidate_comparisons[claim_id]["candidates"][candidate_id][record["attribute"]]
            if record["status"] not in ("observed", "measured"):
                raise ValueError(f"The QC decision compares unavailable evidence for {comparison.verification_id}.")
        actions = [item.action for item in decision.follow_up_requests]
        if len(actions) != len(set(actions)):
            raise ValueError("The QC decision repeated a follow-up action.")
        for item in decision.follow_up_requests:
            if item.action == "acquire_masks" and (not item.targets or set(item.targets) - set(missing_targets)):
                raise ValueError("The QC agent requested masks outside the available follow-up targets.")
            if item.action == "multi_planar_evidence" and item.targets:
                raise ValueError("Multi-planar evidence requests do not accept mask targets.")
