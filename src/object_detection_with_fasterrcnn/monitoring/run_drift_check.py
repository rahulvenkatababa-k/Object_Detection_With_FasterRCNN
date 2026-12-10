"""Drift check: champion's reference vs the last N hours of production records.

Writes drift_summary.json and drift_report.html, pushes metrics to the Pushgateway
(if configured) and logs the run to MLflow so every report stays browsable.
"""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import pandas as pd

from object_detection_with_fasterrcnn.constants import ROOT_DIR
from object_detection_with_fasterrcnn.logger.logger import get_logger, setup_logging
from object_detection_with_fasterrcnn.monitoring.drift import DRIFT_COLUMNS, MIN_CURRENT_ROWS, compute_drift
from object_detection_with_fasterrcnn.monitoring.drift_metrics import push_drift_metrics
from object_detection_with_fasterrcnn.monitoring.loki import fetch_prediction_records
from object_detection_with_fasterrcnn.tracking.reference_store import load_champion_reference
from object_detection_with_fasterrcnn.tracking.run_context import require_tracking_uri
from object_detection_with_fasterrcnn.utils.env import load_env_file

logger = get_logger(__name__)

SUMMARY_FILENAME = "drift_summary.json"
REPORT_FILENAME = "drift_report.html"
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts" / "drift"
DEFAULT_MODEL_NAME = "gun-detector"
DEFAULT_DRIFT_EXPERIMENT = "gun-detector-drift"


def run_drift_check(
    reference: pd.DataFrame,
    reference_info: dict,
    current: pd.DataFrame,
    out_dir: Path,
    window_start: datetime,
    window_end: datetime,
    min_current_rows: int = MIN_CURRENT_ROWS,
) -> dict:
    n_raw = len(current)
    # Identical records (the same image uploaded again) are one observation, not many.
    current = current.drop_duplicates(subset=list(DRIFT_COLUMNS))

    result, snapshot = compute_drift(reference, current, min_current_rows=min_current_rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "checked_at": window_end.isoformat(),
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        **reference_info,
        "n_current_raw": n_raw,
        "n_duplicates_dropped": n_raw - len(current),
        **result.to_dict(),
    }
    (out_dir / SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if snapshot is not None:
        snapshot.save_html(str(out_dir / REPORT_FILENAME))
    return summary


def log_drift_run(summary: dict, out_dir: Path, experiment_name: str) -> str:
    """One MLflow run per check: the browsable history of drift reports."""
    out_dir = Path(out_dir)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=f"drift-{summary['checked_at'][:16]}") as run:
        mlflow.set_tags(
            {
                "status": summary["status"],
                "model_name": summary["model_name"],
                "model_version": summary["model_version"],
                "reference_run_id": summary["reference_run_id"],
                "drifted_columns": ",".join(summary["drifted_columns"]) or "none",
            }
        )
        mlflow.log_metrics(
            {
                "drift_share": summary["drift_share"],
                "n_current": summary["n_current"],
                "n_duplicates_dropped": summary["n_duplicates_dropped"],
            }
        )
        mlflow.log_artifact(str(out_dir / SUMMARY_FILENAME))
        report = out_dir / REPORT_FILENAME
        if summary["status"] != "insufficient_data" and report.exists():
            mlflow.log_artifact(str(report))
    return run.info.run_id


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=float(os.environ.get("DRIFT_WINDOW_HOURS", "24")))
    parser.add_argument("--loki-url", default=os.environ.get("LOKI_URL", "http://localhost:3100"))
    parser.add_argument("--model-name", default=os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME))
    parser.add_argument("--pushgateway", default=os.environ.get("PUSHGATEWAY_URL"))
    parser.add_argument("--window-name", default=os.environ.get("DRIFT_WINDOW_NAME"))
    parser.add_argument("--experiment", default=os.environ.get("DRIFT_EXPERIMENT", DEFAULT_DRIFT_EXPERIMENT))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("DRIFT_OUT_DIR", DEFAULT_OUT_DIR)))
    parser.add_argument("--min-current-rows", type=int, default=MIN_CURRENT_ROWS)
    args = parser.parse_args(argv)

    setup_logging()
    load_env_file()
    require_tracking_uri()

    reference, reference_info = load_champion_reference(args.model_name)

    window_end = datetime.now(UTC)
    window_start = window_end - timedelta(hours=args.hours)
    current = fetch_prediction_records(args.loki_url, window_start, window_end)

    summary = run_drift_check(
        reference, reference_info, current, args.out_dir, window_start, window_end, args.min_current_rows
    )
    logger.info(
        f"Drift check v{summary['model_version']}: {summary['status']} | current={summary['n_current']} "
        f"(dropped {summary['n_duplicates_dropped']} duplicates) | share={summary['drift_share']:.2f} "
        f"| drifted={list(summary['drifted_columns'])}"
    )

    if args.pushgateway:  # alerting first: it matters more than the archive
        window = args.window_name or f"{args.hours:g}h"
        push_drift_metrics(summary, args.pushgateway, window=window)
        logger.info(f"Pushed drift metrics to {args.pushgateway} (window={window})")
    run_id = log_drift_run(summary, args.out_dir, args.experiment)
    logger.info(f"Logged drift report to MLflow run {run_id}")
    return summary


if __name__ == "__main__":
    main()
