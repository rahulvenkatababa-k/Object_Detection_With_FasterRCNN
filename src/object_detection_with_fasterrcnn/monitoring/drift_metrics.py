"""Expose a drift check's result to Prometheus via the Pushgateway.

A CronJob exits after each run, so Prometheus can't scrape it. The job pushes
its numbers to the Pushgateway instead, and Prometheus scrapes that.
"""

from collections.abc import Callable
from datetime import datetime

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

JOB_NAME = "gun-drift-check"
_LABELS = ("model_name", "model_version")


def build_registry(summary: dict) -> CollectorRegistry:
    """One small, fixed set of series per run. Columns are a bounded list (9), so labels are safe."""
    registry = CollectorRegistry()
    values = (summary["model_name"], summary["model_version"])

    def gauge(name: str, doc: str, value: float) -> None:
        Gauge(name, doc, _LABELS, registry=registry).labels(*values).set(value)

    gauge("gun_drift_share", "Share of feature columns that drifted (0-1)", summary["drift_share"])
    gauge("gun_drift_detected", "1 if the last check found dataset drift", float(summary["status"] == "drift"))
    gauge(
        "gun_drift_insufficient_data",
        "1 if the last check had too few records for a verdict",
        float(summary["status"] == "insufficient_data"),
    )
    gauge("gun_drift_current_rows", "Distinct production records compared", summary["n_current"])
    gauge(
        "gun_drift_threshold_changed",
        "1 if production's score_threshold differs from the reference's",
        float(summary["threshold_changed"]),
    )
    gauge(
        "gun_drift_last_success_timestamp_seconds",
        "When the last drift check completed (Unix time)",
        datetime.fromisoformat(summary["checked_at"]).timestamp(),
    )

    per_column = Gauge(
        "gun_drift_column_drifted",
        "1 if this feature drifted in the last check",
        (*_LABELS, "column"),
        registry=registry,
    )
    for column in summary["columns"]:
        per_column.labels(*values, column["column"]).set(float(column["drifted"]))
    return registry


def push_drift_metrics(
    summary: dict,
    gateway: str,
    window: str,
    push: Callable[..., None] = push_to_gateway,
) -> None:
    """PUT semantics: replaces everything previously pushed for this job AND window.

    The grouping key keeps the fast (2h) and daily (24h) checks from overwriting
    each other; the Pushgateway also attaches it as a `window` label to every series.
    """
    push(gateway, job=JOB_NAME, registry=build_registry(summary), grouping_key={"window": window})
