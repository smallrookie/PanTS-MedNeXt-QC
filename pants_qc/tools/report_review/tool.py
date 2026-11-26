"""Extract grounded report claims and review FINDINGS against IMPRESSION."""

from pants_qc.config import DEFAULT_LLM_ENGINE
from pants_qc.llm.structured import structured_generate
from pants_qc.tools.base import BaseTool
from .claims import compare_diameters, diameters_mm, evidence, verification_plan
from .prompts import INSTRUCTIONS
from .schemas import Review
from .sections import resolve_sections


class PanTS_Report_Review_Tool(BaseTool):
    require_llm_engine = True

    def __init__(self, model_string=DEFAULT_LLM_ENGINE):
        super().__init__(
            tool_name="PanTS_Report_Review_Tool", tool_version="2.0.0",
            tool_description=(
                "Extract separate organ and lesion claims and review FINDINGS/IMPRESSION consistency. "
                "Preserves exact quotes, matches subjects, checks presence, location, count, "
                "omissions and reported dimensions. Selects claim-linked segmentation masks "
                "for image verification and identifies unsupported verification requests."
            ),
            input_types={"report": "dict - Required task input report: text (full report), source."},
            output_type="dict - status (execution), review_status, claims, matches, checks, verification_requests, segmentation_targets, report_source. Checks and requests include source evidence.",
            demo_commands=[{
                "command": 'execution = tool.execute(report={"text": "FINDINGS:\\nNo pancreas lesion.\\nIMPRESSION:\\nNo pancreas lesion.", "sections": {"findings": "No pancreas lesion.", "impression": "No pancreas lesion."}, "source": {}})',
                "description": "Review a report supplied by the task input loader.",
            }],
            model_string=model_string,
        )

    def execute(self, report):
        review = structured_generate(self.model_string, "pants_report_review", Review, {"report": report["text"]},
                                   INSTRUCTIONS, max_tokens=8000)
        claims = {claim.id: claim for claim in review.claims}
        if len(claims) != len(review.claims):
            raise ValueError("The report review returned duplicate claim IDs.")
        checks = [check.model_dump() for check in review.checks]
        size_comparisons = []
        for match in review.matches:
            left, right = claims[match.findings_id], claims[match.impression_id]
            if (match.status == "matched" and left.subject_type == right.subject_type
                    and (comparison := compare_diameters(left, right)) is not None):
                size_comparisons.append(comparison)
        for check in checks:
            check["evidence"] = evidence(check["claim_ids"], claims)
        extracted = []
        for claim in review.claims:
            item = claim.model_dump(mode="json")
            values = diameters_mm(claim)
            item["diameters_mm"] = [float(value) for value in values] if values is not None else None
            extracted.append(item)
        requests = verification_plan(review.verification_requests, claims)
        targets = list(dict.fromkeys(target for request in requests for target in request["targets"]))
        if review.pancreatic_presence_check:
            targets = list(dict.fromkeys([*targets, "pancreatic_lesion", "pancreas"]))
        return {
            "status": "success", "tool_version": self.tool_version, "review_status": review.review_status, "claims": extracted,
            "matches": [match.model_dump() for match in review.matches], "checks": checks,
            "size_comparisons": size_comparisons, "missing_sections": review.missing_sections,
            "report_source": report["source"], "llm_engine": self.model_string,
            "verification_requests": requests,
            "report_sections": resolve_sections(review.report_sections, report["text"]),
            "impression_assessment": review.impression_assessment.model_dump() if review.impression_assessment else None,
            "pancreatic_presence_check": review.pancreatic_presence_check,
            "segmentation_targets": targets,
        }
