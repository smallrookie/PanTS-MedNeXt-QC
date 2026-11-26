"""Claim helpers: unit normalization, evidence quotes, verification plans and size comparison."""

from decimal import Decimal

from pants_qc.tools.claim_verification.matching import required_masks
from pants_qc.targets import mask_dependencies


def diameters_mm(claim):
    if claim.diameter_unit is None:
        return None
    return [value * (10 if claim.diameter_unit == "cm" else 1) for value in claim.diameters]


def evidence(identifiers, claims):
    return [
        {"claim_id": key, "section": claims[key].section, "source_text": claims[key].source_text}
        for key in identifiers
    ]


def verification_plan(requests, claims):
    plan = []
    for item in requests:
        request = item.model_dump(mode="json")
        targets = request["targets"].copy()
        for identifier in item.claim_ids:
            targets.extend(required_masks(claims[identifier].model_dump(), item.attribute))
        plan.append({
            **request, "targets": mask_dependencies(targets),
            "status": "planned" if targets else "unsupported",
            "evidence": evidence(request["claim_ids"], claims),
        })
    return plan


def compare_diameters(left, right):
    """Return reported differences and rounding bounds as numerical evidence."""
    pair = (left, right)
    if not any(claim.diameters for claim in pair):
        return None
    values = [diameters_mm(claim) or [] for claim in pair]
    differences = None
    bounds = None
    if values[0] and len(values[0]) == len(values[1]):
        differences = [float(b - a) for a, b in zip(*values)]
        bounds = [
            [float(Decimal(10) ** value.as_tuple().exponent * (10 if claim.diameter_unit == "cm" else 1) / 2)
             for value in claim.diameters]
            for claim in pair
        ]
    return {
        "claim_ids": [left.id, right.id], "diameters_mm": [[float(v) for v in numbers] for numbers in values],
        "impression_minus_findings_mm": differences, "rounding_bounds_mm": bounds,
        "measurement_definitions": [claim.measurement_definition for claim in pair],
    }
