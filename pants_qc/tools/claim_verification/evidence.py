"""Verification records, numeric rows, coverage and the evidence graph built from verified attributes."""

from collections import defaultdict

from .matching import attributes
from .verification import verify_attribute

UNITS = {"volume": "cc", "size": "mm", "count": "count", "mean_hu": "HU"}


def build_records(claims, analysis, lesions, matches, assessments, requested):
    """One record per reported attribute; lesion attributes use the lesion the agent matched, if any."""
    records = []
    for claim in claims:
        match = matches.get(claim["id"])
        lesion = lesions.get(match["lesion_id"]) if match else None
        for attribute, value in attributes(claim).items():
            identifier = f'{claim["id"]}.{attribute}'
            record = verify_attribute(claim, attribute, value, analysis, None if attribute == "count" else lesion)
            record.update(verification_id=identifier, claim_id=claim["id"], attribute=attribute,
                          subject_type=claim["subject_type"], target=claim["target"],
                          reported=claim["diameters_mm"] if attribute == "size" else value,
                          source_text=claim["source_text"], section=claim["section"],
                          match=record["matched_lesion_id"] and match, model_observation=assessments.get(identifier, "unknown"),
                          requested_by_llm=(claim["id"], attribute) in requested)
            records.append(record)
    return records


def request_results(report_review, records):
    results = []
    for index, request in enumerate(report_review["verification_requests"]):
        linked = [item for item in records if item["claim_id"] in request["claim_ids"] and item["attribute"] == request["attribute"]]
        results.append({"request_index": index, "verification_ids": [item["verification_id"] for item in linked],
                        "statuses": sorted({item["status"] for item in linked})})
    return results


def measurement_rows(records):
    rows = []
    for item in records:
        attribute = item["attribute"]
        if attribute not in UNITS:
            continue
        row = {"claim_id": item["claim_id"], "subject_type": item["subject_type"],
               "target": item["target"], "attribute": attribute, "unit": UNITS[attribute],
               "model_value": item["observed"], "report_value": item["reported"], "difference": item["difference"]}
        if attribute == "mean_hu":
            row.update(model_hu_sd=item["observed_hu_sd"], report_hu_plus_minus=item["reported_hu_plus_minus"],
                       report_hu_spread_kind=item["reported_hu_spread_kind"])
        rows.append(row)
    return rows


def evidence_graph(report_review, claims, analysis, records):
    nodes = [{"id": "report_source", "type": "report_source", "source": report_review["report_source"]}]
    nodes += [{"id": f'claim:{claim["id"]}', "type": "claim", "subject_type": claim["subject_type"],
               "source_text": claim["source_text"], "section": claim["section"]} for claim in claims]
    nodes += [{"id": f'candidate:{item["lesion_id"]}', "type": "segmentation_candidate", "evidence_slices": item["evidence_slices"]} for item in analysis["lesions"]]
    edges = [{"source": f'claim:{claim["id"]}', "target": "report_source", "relation": "reported_in"} for claim in claims]
    for item in records:
        key = f'verification:{item["verification_id"]}'
        nodes.append({"id": key, "type": "verification", "status": item["status"], "observed": item["observed"]})
        edges.append({"source": f'claim:{item["claim_id"]}', "target": key, "relation": "checked_by"})
        if item["matched_lesion_id"]:
            edges.append({"source": key, "target": f'candidate:{item["matched_lesion_id"]}', "relation": "matched_to"})
        elif item["attribute"] in ("presence", "count") and item["observed"] is not None:
            edges.extend({"source": key, "target": f'candidate:{candidate["lesion_id"]}', "relation": "observed_candidate"}
                         for candidate in analysis["lesions"])
    return {"nodes": nodes, "edges": edges}


def coverage(claims, records):
    total = len(records)
    supported = sum(item["status"] != "unsupported" for item in records)
    measured = sum(item["observed"] is not None for item in records)
    by_claim = defaultdict(list)
    for item in records:
        by_claim[item["claim_id"]].append(item["observed"] is not None)
    complete = sum(all(values) for values in by_claim.values())
    return {
        "scope": "extracted_attributes_only",
        "claims_total": len(claims), "claims_with_complete_evidence": complete,
        "attributes_total": total, "attributes_supported": supported,
        "attributes_measured": measured,
        "evidence_coverage": measured / total if total else None,
        "supported_evidence_coverage": measured / supported if supported else None,
    }
