"""Per-case audit rows for batch QC: gold labels, report errors and stored-result scoring."""

import json

from pants_qc.evaluation.qc_metrics import case_metrics, empty_case_metrics
from pants_qc.status import NOT_ASSESSABLE, public_qc_status
from pants_qc.tools.claim_verification.matching import is_pancreatic_lesion


def pancreatic_candidate_count(analysis):
    count = analysis.get("lesion_detection", {}).get("candidate_count")
    return count if type(count) is int and count >= 0 else None


def report_error_for(gold, label):
    if gold is None or label not in ("positive", "negative"):
        return None
    if label == "negative" and gold == 1:
        return "missed_tumor"
    if label == "positive" and gold == 0:
        return "reported_tumor_in_gold_negative"
    return "none"


def new_case_row(case_id, gold, report):
    # The report label comes from the LLM's impression assessment and is filled in by record_case_qc.
    label, reason = ("missing", "missing_report") if report is None else ("unlabeled", "pending_llm_review")
    error = None
    return {
        "case_id": case_id, "tumor_gold": gold, "report_label": label, "report_label_reason": reason,
        "segmentation_pancreatic_candidate_count": None, "report_segmentation_presence": None,
        "report_segmentation_location": None,
        "report_error": error, "qc_run_status": "not_run", "qc_status": None, "qc_presence_assessed": False,
        "presence_alert": None, "presence_omission_alert": None, "alert_report_negative": False, "alert_report_positive": False,
        "presence_conflict_ids": "", "error_message": "", **empty_case_metrics(),
    }


def record_case_qc(row, result, report):
    if result["case_id"] != row["case_id"] or result["report"]["text"] != report["text"]:
        raise ValueError("Stored QC result does not match the case ID and workbook report.")
    assessment = result["report_review"].get("impression_assessment")
    if not assessment:
        raise ValueError("Stored QC result has no LLM impression assessment.")
    label = assessment["pancreatic_tumor"]
    row.update(report_label=label, report_label_reason=assessment["reason"],
               report_error=report_error_for(row["tumor_gold"], label))
    if result.get("qc_status") == NOT_ASSESSABLE:
        info = result["qc_not_assessable"]
        row.update(qc_run_status="not_assessable", qc_status=NOT_ASSESSABLE,
                   error_message=f'{info["code"]}: {info["reason"]}')
        return
    omission = result.get("pancreatic_lesion_omission")
    omission_alert = omission["alert"] if omission is not None else None
    candidate_count = (omission["candidate_count"] if omission is not None
                       else pancreatic_candidate_count(result.get("lesion_analysis", {})))
    if candidate_count is None:
        comparison = "segmentation_unavailable"
    elif row["report_label"] not in ("positive", "negative"):
        comparison = "report_undetermined"
    elif (row["report_label"] == "positive") == (candidate_count > 0):
        comparison = "agreement"
    else:
        comparison = ("report_negative_segmentation_positive" if candidate_count > 0
                      else "report_positive_segmentation_negative")

    pancreatic = [record for record in result["claim_verification"]["records"] if is_pancreatic_lesion(record)]
    locations = {record["model_observation"] for record in pancreatic if record["attribute"] == "location"}
    location = "agreement" if "agreement" in locations else "not_assessable"
    if "conflict" in locations:
        location = "conflict"
    comparable = [record for record in pancreatic
                  if record["attribute"] == "presence"
                  and record["model_observation"] in ("agreement", "conflict")
                  and isinstance(record["reported"], bool) and isinstance(record["observed"], bool)]
    conflicts = [record for record in comparable if record["model_observation"] == "conflict"]
    decision = result.get("qc_decision") or {}
    if "presence_alerts" in decision:
        directions = decision["presence_alerts"]
        assessed = directions is not None or omission_alert is not None
        alert_negative = "report_negative" in (directions or ())
        alert_positive = "report_positive" in (directions or ())
    else:
        assessed = bool(comparable) or omission_alert is not None
        alert_negative = any(not record["reported"] and record["observed"] for record in conflicts)
        alert_positive = any(record["reported"] and not record["observed"] for record in conflicts)
    alert_negative = alert_negative or bool(omission_alert)
    row.update(
        segmentation_pancreatic_candidate_count=candidate_count, report_segmentation_presence=comparison,
        report_segmentation_location=location,
        qc_run_status="completed", qc_status=public_qc_status(result["qc_status"]), qc_presence_assessed=assessed,
        presence_alert=(alert_negative or alert_positive) if assessed else None, presence_omission_alert=omission_alert,
        alert_report_negative=alert_negative, alert_report_positive=alert_positive,
        presence_conflict_ids=", ".join(dict.fromkeys(record["verification_id"] for record in conflicts)),
    )
    row.update(case_metrics(row, result))


def restore_case_status(row, report, image_path, directory):
    result_file = directory / "result.json"
    if result_file.is_file():
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
            record_case_qc(row, result, report)
            return
        except (KeyError, TypeError, ValueError, OSError) as exc:
            row.update(qc_run_status="invalid_result", error_message=str(exc))
    failure_file = directory / "qc_error.txt"
    if image_path is not None and not image_path.is_file():
        row["qc_run_status"] = "missing_ct"
    elif failure_file.is_file():
        row.update(qc_run_status="failed", error_message=failure_file.read_text(encoding="utf-8").rstrip("\n"))
