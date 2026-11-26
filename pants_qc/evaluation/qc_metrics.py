"""Case-level QC fields and cohort metrics derived from stored QC results."""

from collections import Counter
from statistics import mean, median

OUTCOMES = ("tp", "fp", "fn", "tn", "unavailable")
CLAIM_FIELDS = ("case_id", "verification_id", "subject_type", "target", "attribute", "reported", "observed",
                "difference", "unit", "model_observation", "status", "matched_lesion_id")


def rate(numerator, denominator):
    """Return a proportion and its two-sided 95% Wilson interval."""
    if not denominator:
        return {"numerator": numerator, "denominator": denominator, "value": None, "ci95": None}
    z = 1.959963984540054
    proportion = numerator / denominator
    correction = 1 + z**2 / denominator
    center = (proportion + z**2 / (2 * denominator)) / correction
    margin = z * ((proportion * (1 - proportion) + z**2 / (4 * denominator)) / denominator)**0.5 / correction
    return {"numerator": numerator, "denominator": denominator, "value": proportion,
            "ci95": [max(0., center - margin), min(1., center + margin)]}


def outcome(predicted, actual):
    """Confusion-matrix cell for one case; None inputs are unavailable."""
    if predicted is None or actual is None:
        return "unavailable"
    return ("tp" if actual else "fp") if predicted else ("fn" if actual else "tn")


def alert_outcome(alert, error, expected):
    return None if error is None else outcome(bool(alert), error == expected)


def case_metrics(row, result):
    """Fields recorded per case for later QC metrics; call after the alert fields are set."""
    count = row["segmentation_pancreatic_candidate_count"]
    present = None if count is None else count > 0
    analysis = result.get("lesion_analysis") or {}
    lesions = analysis.get("lesions") or []
    gold = row["tumor_gold"]
    records = (result.get("claim_verification") or {}).get("records") or []
    observations = Counter(record.get("model_observation") for record in records)
    evaluation = result.get("segmentation_evaluation") or {}
    targets = evaluation.get("targets") or {}
    lesion, pancreas = targets.get("pancreatic_lesion"), targets.get("pancreas")
    label_present = None if lesion is None else lesion["gt_voxels"] > 0
    return {
        "retry_count": row.get("retry_count", 0),
        "elapsed_seconds": sum(entry.get("elapsed_seconds", 0) for entry in result.get("execution_trace", [])),
        "pancreatic_lesion_addressed": result["report_review"]["impression_assessment"]["pancreatic_lesion_addressed"],
        "seg_present": present,
        "seg_total_volume_cc": (analysis.get("mask_measurements") or {}).get("pancreatic_lesion", {}).get("volume_cc"),
        "seg_max_candidate_volume_cc": max((item["volume_cc"] for item in lesions), default=None),
        "segmentation_error": None if gold is None else outcome(present, gold == 1),
        "label_status": evaluation.get("status", "not_evaluated"),
        "label_lesion_voxels": None if lesion is None else lesion["gt_voxels"],
        "label_lesion_present": label_present,
        "seg_vs_label": None if lesion is None else outcome(lesion["pred_voxels"] > 0, label_present),
        "lesion_dice": lesion["dice"] if lesion and lesion["gt_voxels"] else None,
        "pancreas_dice": pancreas["dice"] if pancreas and pancreas["gt_voxels"] else None,
        "lesion_pred_components_tp": None if lesion is None else lesion["pred_components_tp"],
        "lesion_pred_components_fp": None if lesion is None else lesion["pred_components_fp"],
        "lesion_gt_components": None if lesion is None else lesion["gt_components"],
        "lesion_gt_components_detected": None if lesion is None else lesion["gt_components_detected"],
        "alert_outcome_negative": alert_outcome(row["alert_report_negative"], row["report_error"], "missed_tumor"),
        "alert_outcome_positive": alert_outcome(
            row["alert_report_positive"], row["report_error"], "reported_tumor_in_gold_negative"),
        "n_checks": len(records), "n_agreement": observations["agreement"], "n_conflict": observations["conflict"],
        "n_not_verified": sum(record.get("status") in ("not_verified", "unmatched") for record in records),
        "follow_up_rounds": len(result.get("follow_up_rounds") or []),
    }


def empty_case_metrics():
    return {name: None for name in (
        "elapsed_seconds", "pancreatic_lesion_addressed", "seg_present", "seg_total_volume_cc",
        "seg_max_candidate_volume_cc", "segmentation_error", "label_status", "label_lesion_voxels",
        "label_lesion_present", "seg_vs_label", "lesion_dice", "pancreas_dice", "lesion_pred_components_tp",
        "lesion_pred_components_fp", "lesion_gt_components", "lesion_gt_components_detected",
        "alert_outcome_negative", "alert_outcome_positive", "n_checks", "n_agreement", "n_conflict",
        "n_not_verified", "follow_up_rounds")} | {"retry_count": 0}


def claim_rows(case_id, result):
    rows = []
    for record in (result.get("claim_verification") or {}).get("records") or []:
        rows.append({"case_id": case_id, **{name: record.get(name) for name in CLAIM_FIELDS[1:]}})
    return rows


def confusion(rows, field):
    counts = Counter(row[field] for row in rows if row[field] is not None)
    table = {name: counts[name] for name in OUTCOMES}
    tp, fp, fn, tn = (table[name] for name in OUTCOMES[:4])
    return {**table, "sensitivity": rate(tp, tp + fn), "specificity": rate(tn, tn + fp), "ppv": rate(tp, tp + fp),
            "npv": rate(tn, tn + fn)}


def alert_confusion(rows, field):
    table = confusion(rows, field)
    tp, fp, fn = table["tp"], table["fp"], table["fn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {**{name: table[name] for name in OUTCOMES}, "precision": table["ppv"], "recall": table["sensitivity"], "f1": f1}


def percentile(values, quantile):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(quantile * len(ordered)))]


def distribution(values):
    values = [value for value in values if value is not None]
    return {"n": len(values), "mean": mean(values) if values else None, "median": median(values) if values else None}


def summarize_extra(rows):
    completed = [row for row in rows if row["qc_run_status"] == "completed"]
    elapsed = [row["elapsed_seconds"] for row in completed if row["elapsed_seconds"] is not None]
    scored = [row for row in rows if row["report_error"] is not None]
    errors = Counter(row["report_error"] for row in scored)
    labeled = [row for row in completed if row["lesion_gt_components"] is not None]
    return {
        "run": {
            "completed": len(completed), "retries": sum(row["retry_count"] or 0 for row in rows),
            "elapsed_seconds": {"median": median(elapsed) if elapsed else None, "p95": percentile(elapsed, 0.95)},
            "follow_up_rounds": distribution([row["follow_up_rounds"] for row in completed]),
        },
        "report_accuracy": {
            "scored_cases": len(scored), "errors": dict(errors),
            "error_rate": rate(len(scored) - errors["none"], len(scored)),
            "indeterminate": sum(row["report_label"] == "indeterminate" for row in rows),
        },
        "segmentation_vs_gold": confusion(completed, "segmentation_error"),
        "segmentation_vs_label": {
            "lesion_presence": confusion(completed, "seg_vs_label"),
            "lesion_dice": distribution([row["lesion_dice"] for row in completed]),
            "pancreas_dice": distribution([row["pancreas_dice"] for row in completed]),
            "lesion_level_precision": rate(sum(row["lesion_pred_components_tp"] for row in labeled),
                                           sum(row["lesion_pred_components_tp"] + row["lesion_pred_components_fp"] for row in labeled)),
            "lesion_level_recall": rate(sum(row["lesion_gt_components_detected"] for row in labeled),
                                        sum(row["lesion_gt_components"] for row in labeled)),
            "label_statuses": dict(Counter(row["label_status"] for row in completed)),
        },
        "alert_confusion": {
            "missed_tumor": alert_confusion(completed, "alert_outcome_negative"),
            "overcalled_tumor": alert_confusion(completed, "alert_outcome_positive"),
        },
    }


def segmentation_comparison(rows):
    table = {label: dict(candidate_present=0, no_candidate=0, unavailable=0)
             for label in ("positive", "negative", "indeterminate", "missing", "unlabeled")}
    for row in rows:
        count = row["segmentation_pancreatic_candidate_count"]
        if count is None:
            result = "unavailable"
        else:
            result = "candidate_present" if count else "no_candidate"
        table[row["report_label"]][result] += 1

    positive, negative = table["positive"], table["negative"]
    comparable = sum(result["candidate_present"] + result["no_candidate"] for result in (positive, negative))
    disagreements = positive["no_candidate"] + negative["candidate_present"]
    return {
        "pancreatic_presence": {
            "cross_tab": table,
            "disagreement_rate": rate(disagreements, comparable),
        },
    }


def directional_alert_metrics(rows, alert_field, expected_error):
    """Score one alert direction using one observation per case."""
    alert_cases = [row for row in rows if row[alert_field]]
    confirmed = sum(row["report_error"] == expected_error for row in alert_cases)
    error_cases = sum(row["report_error"] == expected_error for row in rows)
    return {"precision": rate(confirmed, len(alert_cases)), "recall": rate(confirmed, error_cases)}


def summarize(rows):
    # Cases the QC could not assess are reported separately instead of counting as missed alerts.
    scorable = [row for row in rows if row["report_error"] is not None and row["qc_run_status"] != "not_assessable"]
    pending = sum(row["qc_run_status"] == "not_run" and row["tumor_gold"] is not None
                  and row["report_label"] != "missing" for row in rows)
    return {
        **summarize_extra(rows),
        "report_vs_segmentation": segmentation_comparison(rows),
        "qc_alerts": {
            "missed_tumor": directional_alert_metrics(scorable, "alert_report_negative", "missed_tumor"),
            "overcalled_tumor": directional_alert_metrics(
                scorable, "alert_report_positive", "reported_tumor_in_gold_negative",
            ),
            "scored_cases": len(scorable),
            "not_assessable_cases": sum(row["qc_run_status"] == "not_assessable" for row in rows),
            "pending_scorable_cases": pending,
            "unscored_alerts": sum(row["report_error"] is None and row["presence_alert"] is True for row in rows),
        },
        "cohort": {
            "cases": len(rows),
            "gold_positive": sum(row["tumor_gold"] == 1 for row in rows),
            "gold_negative": sum(row["tumor_gold"] == 0 for row in rows),
            "gold_unavailable": sum(row["tumor_gold"] is None for row in rows),
            "report_labels": dict(Counter(row["report_label"] for row in rows)),
            "qc_run_statuses": dict(Counter(row["qc_run_status"] for row in rows)),
        },
    }


def summarize_measurements(claims):
    """Reported-versus-segmentation differences per measured attribute."""
    summary = {}
    for attribute in ("size", "volume", "mean_hu", "count"):
        values = []
        for claim in claims:
            if claim["attribute"] != attribute or claim["status"] != "measured":
                continue
            difference = claim["difference"]
            values.extend(item for item in (difference if isinstance(difference, list) else [difference])
                          if isinstance(item, (int, float)))
        summary[attribute] = {
            "n": len(values), "mae": mean(abs(value) for value in values) if values else None,
            "mean_difference": mean(values) if values else None,
        }
    return summary
