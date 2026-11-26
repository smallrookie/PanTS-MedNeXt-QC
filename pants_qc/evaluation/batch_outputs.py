"""Atomic writers for the batch QC audit, claims and metrics files."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import csv
import io
import json

from pants_qc.evaluation.qc_metrics import CLAIM_FIELDS, claim_rows, summarize, summarize_measurements


def write_text_atomically(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(text)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def collect_claims(rows, results_dir):
    claims = []
    for row in rows:
        if row["qc_run_status"] == "completed":
            result = json.loads((results_dir / row["case_id"] / "result.json").read_text(encoding="utf-8"))
            claims.extend(claim_rows(row["case_id"], result))
    return claims


def csv_text(fieldnames, rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(fieldnames))
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def write_metrics(output, rows, mode, claims=()):
    metrics = {"mode": mode, **summarize(rows), "measurements": summarize_measurements(claims)}
    write_text_atomically(output / "claims.csv", csv_text(CLAIM_FIELDS, claims))
    write_text_atomically(output / "cases.csv", csv_text(rows[0], rows))
    write_text_atomically(output / "metrics.json", json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics
