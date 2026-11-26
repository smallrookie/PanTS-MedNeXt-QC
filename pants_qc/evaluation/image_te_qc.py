"""Run ImageTe report QC and evaluate alerts against the workbook tumor label."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import threading
from time import perf_counter, strftime
import traceback

from pants_qc.config import DEFAULT_GPU_ID, DEFAULT_LLM_ENGINE, DEFAULT_SEG_TIMEOUT
from pants_qc.errors import TRANSIENT_CODES
from pants_qc.evaluation.batch_outputs import collect_claims, write_metrics, write_text_atomically
from pants_qc.evaluation.case_rows import new_case_row, record_case_qc, restore_case_status
from pants_qc.evaluation.qc_metrics import rate, summarize  # noqa: F401  (re-exported for callers and tests)
from pants_qc.evaluation.segmentation_eval import evaluate_against_labels
from pants_qc.paths import DEFAULT_METADATA, MODEL_DIR, ROOT
from pants_qc.progress import reset_reporter, set_reporter
from pants_qc.pipeline.inputs import DEFAULT_SHEET, load_case, metadata_rows, parse_report

CASE_RETRY_LIMIT = 3


def read_batch_metadata(path, sheet, case_ids):
    reports = {}
    columns = ("PanTS ID", "tumor?", "structured report")
    with metadata_rows(path, sheet, *columns, optional=("spacing",)) as ((_, _, report_col, _), rows):
        for number, (case_id, value, raw_text, spacing) in rows:
            if case_id not in case_ids:
                continue
            if case_id in reports:
                raise ValueError(f"Duplicate PanTS ID in the workbook: {case_id}")
            gold = int(value) if value in (0, 1, "0", "1") else None
            report = (parse_report(raw_text, path, sheet, number, report_col, spacing=spacing)
                      if isinstance(raw_text, str) and raw_text.strip() else None)
            reports[case_id] = gold, report
    return reports


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def prepare_run(output, args, policy):
    config = {
        "image_root": str(args.image_root), "metadata": str(args.metadata), "sheet": args.sheet,
        "metadata_sha256": digest(args.metadata), "llm_engine": args.llm_engine,
        "follow_up_budget": args.follow_up_budget, "policy": policy,
        "model_sha256": {name: digest(MODEL_DIR / name)
                         for name in ("dataset.json", "plans.json", "fold_all/checkpoint_best.pth")},
    }
    path = output / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("The saved run configuration differs. Use a new --output-dir for this configuration.")
    else:
        if any((output / "cases").glob("*/result.json")):
            raise ValueError("The output directory has case results without a run configuration. Use --metrics-only to score them.")
        write_text_atomically(path, json.dumps(config, indent=2) + "\n")


class BatchProgress:
    """Progress bar that also shows what each running case is doing and how finished cases were judged."""

    def __init__(self, tqdm, total, initial, verdicts):
        self.bar = tqdm(total=total, initial=initial, desc="QC", unit="case", dynamic_ncols=True,
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]")
        self.lock = threading.Lock()
        self.active = {}
        self.verdicts = Counter(verdicts)
        self.failed = 0
        self.retrying = 0
        self.refresh()

    def refresh(self):
        parts = []
        if self.active:
            parts.append("running " + ", ".join(f"{case} {stage}" for case, stage in self.active.items()))
        verdicts = ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in sorted(self.verdicts.items()))
        if verdicts:
            parts.append(verdicts)
        if self.retrying:
            parts.append(f"{self.retrying} to retry")
        if self.failed:
            parts.append(f"{self.failed} failed")
        self.bar.set_postfix_str(" | ".join(parts), refresh=True)

    def stage(self, case_id, stage):
        with self.lock:
            self.active[case_id] = stage
            self.refresh()

    def finish(self, case_id, verdict=None, *, retry=False, failed=False):
        with self.lock:
            self.active.pop(case_id, None)
            if verdict:
                self.verdicts[verdict] += 1
            self.retrying += retry
            self.failed += failed
            if not retry:
                self.bar.update(1)
            self.refresh()

    def requeued(self):
        with self.lock:
            self.retrying = 0
            self.refresh()

    def write(self, message):
        self.bar.write(message)

    def close(self):
        self.bar.close()


def run_batch_qc(cases, rows, metadata, results_dir, args, policy, ):
    from tqdm import tqdm

    from pants_qc.pipeline.workflow import review_case, run_reviewed_case

    options = dict(gpu_id=args.gpu_id, seg_timeout=args.seg_timeout, policy=policy, follow_up_budget=args.follow_up_budget)

    def process_case(folder, directory, retry):
        case = load_case(folder / "ct.nii.gz", report=metadata[folder.name][1])
        case["output_dir"] = str(results_dir / folder.name)
        review_case(case, args.llm_engine)
        run_reviewed_case(case, directory, **options)
        unavailable = case.get("qc_not_assessable")
        if unavailable and unavailable["code"] in TRANSIENT_CODES and retry < CASE_RETRY_LIMIT:
            # A segmentation failure may be transient; use the case retries before recording it as not assessable.
            raise RuntimeError(f'{unavailable["code"]}: {unavailable["reason"]}')
        label_root = getattr(args, "label_root", None)
        try:
            case["segmentation_evaluation"] = evaluate_against_labels(
                label_root / folder.name if label_root else None, case.get("segmentation", {}).get("mask_files", {}))
        except Exception as exc:  # A reference-label problem must not fail the QC of the case.
            case["segmentation_evaluation"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "targets": {}}
        return case

    def run_job(job, retry):
        """Run one whole case in a worker thread; logs go to the case's own qc.log, never to shared streams."""
        _, folder, _ = job
        directory = results_dir / folder.name
        directory.mkdir(parents=True, exist_ok=True)
        log_path = directory / "qc.log"
        action = f"QC retry {retry}/{CASE_RETRY_LIMIT}" if retry else "running QC"
        tracker.write(f"{folder.name}: {action}")
        started = perf_counter()
        with log_path.open("a" if retry else "w", encoding="utf-8") as log:
            print(action, file=log)

            def on_stage(stage):
                tracker.stage(folder.name, stage)
                print(f"{strftime('%H:%M:%S')} {stage}", file=log, flush=True)

            token = set_reporter(on_stage)
            tracker.stage(folder.name, "loading")
            try:
                return process_case(folder, directory, retry)
            except Exception:
                traceback.print_exc(file=log)
                raise
            finally:
                reset_reporter(token)
                durations[folder.name] = perf_counter() - started

    pending = [
        (index, folder, row)
        for index, (folder, row) in enumerate(zip(cases, rows), start=1)
        if row["qc_run_status"] in ("not_run", "invalid_result", "failed")
    ]
    pending_ids = {folder.name for _, folder, _ in pending}
    tracker = BatchProgress(tqdm, len(cases), len(cases) - len(pending), [
        row["qc_status"] for folder, row in zip(cases, rows)
        if folder.name not in pending_ids and row.get("qc_status")])
    durations = {}
    executor = ThreadPoolExecutor(max_workers=args.llm_concurrency, thread_name_prefix="qc")
    try:
        for retry in range(CASE_RETRY_LIMIT + 1):
            if not pending:
                break
            failed = []
            tracker.requeued()
            futures = {executor.submit(run_job, job, retry): job for job in pending}
            for future in as_completed(futures):
                _, folder, row = job = futures[future]
                directory = results_dir / folder.name
                result_file, failure_file = directory / "result.json", directory / "qc_error.txt"
                try:
                    case = future.result()
                    completed = {**row, "error_message": "", "retry_count": retry}
                    record_case_qc(completed, case, metadata[folder.name][1])
                    write_text_atomically(result_file, json.dumps(case, ensure_ascii=False, indent=2) + "\n")
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    will_retry = retry < CASE_RETRY_LIMIT
                    if will_retry:
                        failed.append(job)
                        status = "QC failed, queued for retry"
                    else:
                        status = f"QC failed after {retry} retries"
                        error = f"{status}. {error}"
                    tracker.finish(folder.name, retry=will_retry, failed=not will_retry)
                    row.update(qc_run_status="failed", error_message=error, retry_count=retry)
                    write_text_atomically(failure_file, error + "\n")
                    tracker.write(f"{folder.name}: {status} after {durations.get(folder.name, 0):.0f} s. See {directory / 'qc.log'}")
                else:
                    row.update(completed)
                    failure_file.unlink(missing_ok=True)
                    verdict = case.get("qc_status") or "unknown"
                    tracker.finish(folder.name, verdict)
                    tracker.write(f"{folder.name}: {verdict.replace('_', ' ')} ({durations.get(folder.name, 0):.0f} s)")
            pending = failed
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        tracker.close()


def run_and_score(output, cases, metadata, args):
    results_dir = args.results_dir or output / "cases"
    if not args.metrics_only:
        policy = json.loads(args.policy.read_text(encoding="utf-8")) if args.policy else None
        prepare_run(output, args, policy)

    rows = [new_case_row(case.name, *metadata.get(case.name, (None, None))) for case in cases]
    for folder, row in zip(cases, rows):
        if folder.name not in metadata:
            row["qc_run_status"] = "missing_metadata"
        elif metadata[folder.name][1] is None:
            row["qc_run_status"] = "missing_report"
        else:
            image_path = folder / "ct.nii.gz" if args.image_root is not None else None
            restore_case_status(row, metadata[folder.name][1], image_path, results_dir / folder.name)

    interrupted = False
    try:
        if not args.metrics_only:
            run_batch_qc(cases, rows, metadata, results_dir, args, policy)
    except KeyboardInterrupt:
        interrupted = True
    metrics = write_metrics(output, rows, "metrics_only" if args.metrics_only else "batch_qc",
                            collect_claims(rows, results_dir))
    verdicts = Counter(row["qc_status"] for row in rows if row.get("qc_status"))
    if verdicts:
        print("Verdicts: " + ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in sorted(verdicts.items())))
    print(f"Metrics: {output / 'metrics.json'}")
    print(f"Case audit: {output / 'cases.csv'}")
    print(json.dumps(metrics["cohort"], indent=2))
    if interrupted:
        return 130
    failed = metrics["cohort"]["qc_run_statuses"]
    return int(bool(failed.get("failed") or failed.get("invalid_result")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--image-root", type=Path, default=None,
                        help="Directory containing PanTS_* CT case folders (<case>/ct.nii.gz); required unless --metrics-only is set")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--sheet", default=DEFAULT_SHEET)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/qc_imagete")
    parser.add_argument("--gpu-id", default=DEFAULT_GPU_ID, help="Physical GPU index for segmentation")
    parser.add_argument("--llm-engine", default=DEFAULT_LLM_ENGINE)
    parser.add_argument("--llm-concurrency", type=int, default=1,
                        help="Maximum cases processed concurrently (review, segmentation and verification); default 1 (serial QC)")
    parser.add_argument("--label-root", type=Path, default=None,
                        help="Optional reference label root (<case>/segmentations/*.nii.gz) for scoring segmentation")
    parser.add_argument("--seg-timeout", type=int, default=DEFAULT_SEG_TIMEOUT)
    parser.add_argument("--follow-up-budget", type=int, default=1)
    parser.add_argument("--policy", type=Path, help="JSON file with explicit report slice mapping")
    parser.add_argument("--limit", type=int, help="Process only the first N sorted case IDs")
    parser.add_argument("--metrics-only", action="store_true", help="Score saved case JSON files without running QC")
    parser.add_argument("--results-dir", type=Path, help="Read case folders from this directory in metrics-only mode")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.llm_concurrency < 1:
        parser.error("--llm-concurrency must be positive")
    if args.seg_timeout < 1 or args.follow_up_budget < 0:
        parser.error("--seg-timeout must be positive and --follow-up-budget must be nonnegative")
    if args.results_dir is not None and not args.metrics_only:
        parser.error("--results-dir requires --metrics-only")
    if args.image_root is None and not args.metrics_only:
        parser.error("--image-root is required unless --metrics-only is set")
    for field in ("image_root", "metadata", "output_dir", "results_dir", "label_root"):
        if (value := getattr(args, field)) is not None:
            setattr(args, field, value.expanduser().resolve())

    if args.results_dir is not None and not args.results_dir.is_dir():
        parser.error(f"Case results directory not found: {args.results_dir}")
    case_source = args.image_root if args.image_root is not None else (args.results_dir or args.output_dir / "cases")
    cases = sorted(folder for folder in case_source.glob("PanTS_*") if folder.is_dir())[:args.limit]
    if not cases:
        parser.error(f"No PanTS case directories found in {case_source}")

    try:
        metadata = read_batch_metadata(args.metadata, args.sheet, {case.name for case in cases})
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / ".batch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run_and_score(args.output_dir, cases, metadata, args)
    except BlockingIOError:
        parser.exit(1, "Another batch process is using the output directory.\n")
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Unable to evaluate ImageTe: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
