"""Pydantic schemas for report review and QC decisions."""

from decimal import Decimal
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, WithJsonSchema

from pants_qc.targets import GROUP_TARGETS

SegmentationTarget = Enum(
    "SegmentationTarget", {name: name for names in GROUP_TARGETS.values() for name in names}, type=str,
)
ReportedDecimal = Annotated[Decimal, WithJsonSchema({"type": "string", "pattern": r"^[+-]?[0-9]+([.][0-9]+)?$"}, mode="validation")]


class Claim(BaseModel):
    id: str
    section: Literal["findings", "impression"]
    source_text: str
    subject_type: Literal["organ", "lesion"] = Field(description="Whether the statement describes an organ or a lesion in that organ")
    target: str = Field(description="English organ or lesion name, e.g. pancreatic_lesion")
    lesion_id: str | None = Field(description="Section-local lesion label; null if unspecified")
    present: bool | None = Field(description="Lesion presence or absence for lesion claims; null for organ size/volume claims")
    count: int | None = Field(description="Explicit total lesion count only; lesion numbering or 'a mass' does not establish a total")
    locations: list[str] = Field(description="Explicit English locations, e.g. pancreas_head")
    diameters: list[ReportedDecimal] = Field(description="Numeric strings preserving reported precision; [] if absent")
    diameter_unit: Literal["cm", "mm"] | None
    volume_cc: float | None = Field(description="Explicit volume for this organ or lesion in cc; null if absent")
    mean_hu: FiniteFloat | None = Field(default=None, description="Explicit mean CT attenuation in HU")
    hu_plus_minus: FiniteFloat | None = Field(default=None, ge=0, description="Number following ± or +/- in the reported mean HU")
    hu_spread_kind: Literal["sd", "se", "ci"] | None = Field(default=None, description="Meaning of ± when explicitly stated: standard deviation, standard error, or confidence interval")
    measurement_definition: str | None
    reported_image_number: int | None


class Match(BaseModel):
    findings_id: str
    impression_id: str
    status: Literal["matched", "uncertain"]
    reason: str


class Check(BaseModel):
    kind: Literal["presence", "location", "count", "size", "omission", "unsupported", "matching", "section_missing", "extraction"]
    status: Literal["consistent", "inconsistent", "needs_review"]
    claim_ids: list[str]
    reason: str


class VerificationRequest(BaseModel):
    claim_ids: list[str]
    attribute: Literal["presence", "location", "count", "size", "volume", "mean_hu"]
    targets: list[SegmentationTarget]
    reason: str


class ImpressionAssessment(BaseModel):
    pancreatic_tumor: Literal["positive", "negative", "indeterminate"] = Field(
        description="What the report as a whole concludes about a pancreatic tumor or lesion")
    reason: str = Field(description="Brief justification quoting the deciding report text")
    pancreatic_lesion_addressed: bool = Field(
        description="True if FINDINGS or IMPRESSION says anything about the presence, absence or description of "
                    "a pancreatic tumor, mass or lesion (including 'no lesion'); false if neither section does")
    impression_text: str = Field(default="", description="The IMPRESSION text copied verbatim; empty if the report has none")
    impression_addresses_pancreas: bool | None = Field(
        default=None, description="True if the IMPRESSION itself says anything about the pancreas or a pancreatic lesion")


class ReportSections(BaseModel):
    findings: str = Field(description="The FINDINGS part of the report copied verbatim, never paraphrased; empty if the report has none")
    impression: str = Field(description="The IMPRESSION part of the report copied verbatim, never paraphrased; empty if the report has none")


class Review(BaseModel):
    review_status: Literal["consistent", "inconsistent", "needs_review"]
    claims: list[Claim]
    matches: list[Match]
    checks: list[Check]
    verification_requests: list[VerificationRequest]
    report_sections: ReportSections | None = None
    impression_assessment: ImpressionAssessment | None = None
    pancreatic_presence_check: Literal["impression_default_negative", "lesion_omission"] | None = Field(
        default=None, description="An extra pancreatic lesion segmentation check requested by the agent")
    missing_sections: list[Literal["findings", "impression"]] = Field(
        default_factory=list, description="Sections the report lacks or leaves empty")


class LesionMatch(BaseModel):
    claim_ids: list[str] = Field(min_length=1)
    lesion_id: str
    reason: str = Field(min_length=1)


class ImageComparison(BaseModel):
    verification_id: str = Field(description="Exact verification_id from a supplied verification record")
    observation: Literal["agreement", "conflict", "unknown"]


class FollowUpRequest(BaseModel):
    action: Literal["acquire_masks", "multi_planar_evidence"]
    targets: list[SegmentationTarget] = Field(default_factory=list)
    reason: str = Field(min_length=1)


class QCDecision(BaseModel):
    qc_status: Literal["needs_review", "consistent"] = Field(description="Verdict for the pancreatic lesion comparison")
    reason: str = Field(min_length=1, description="Concise rationale for the case summary, grounded in the report and segmentation")
    presence_omission_alert: bool | None = Field(description="Whether segmentation suggests a pancreatic lesion omitted from the report, or null if it cannot be assessed")
    presence_alerts: list[Literal["report_negative", "report_positive"]] | None = Field(
        description="Directions of actionable presence discrepancies for explicit lesion claims. Null if unassessable.")
    claim_ids: list[str] = Field(default_factory=list, description="Report claim IDs cited in the case rationale")
    candidate_ids: list[str] = Field(default_factory=list, description="Segmentation candidate IDs cited in the case rationale")
    lesion_matches: list[LesionMatch] = Field(default_factory=list)
    comparisons: list[ImageComparison] = Field(default_factory=list)
    follow_up_requests: list[FollowUpRequest] = Field(default_factory=list)
    review_actions: list[str] = Field(default_factory=list, description="Checks needed to resolve the pancreatic lesion comparison")
