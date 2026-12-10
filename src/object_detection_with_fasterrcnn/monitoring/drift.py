"""Compare production records with the reference: which features drifted, and is it enough to act on.

Decision rule: drift = at least `drift_share` of the feature columns drifted.
A single drifted column is reported as a clue, not an alarm: with 9 columns tested
at p < 0.05, one false positive somewhere is likely even when nothing changed.
"""

from dataclasses import asdict, dataclass

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift

from object_detection_with_fasterrcnn.monitoring.features import IMAGE_FEATURES, PREDICTION_FEATURES

DRIFT_COLUMNS = (*IMAGE_FEATURES, *PREDICTION_FEATURES)
DEFAULT_DRIFT_SHARE = 0.5
MIN_CURRENT_ROWS = 30

STATUS_OK = "ok"
STATUS_DRIFT = "drift"
STATUS_INSUFFICIENT = "insufficient_data"


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    method: str  # e.g. "K-S p_value", "Wasserstein distance (normed)"
    threshold: float
    score: float
    drifted: bool


@dataclass(frozen=True)
class DriftResult:
    status: str
    n_reference: int
    n_current: int
    drift_share: float
    drifted_columns: tuple[str, ...]
    columns: tuple[ColumnDrift, ...]
    threshold_changed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _is_drifted(method: str, score: float, threshold: float) -> bool:
    """p-value tests: small p means different. Distance methods: large distance means different."""
    if "p_value" in method:
        return score < threshold
    return score >= threshold


def _parse(snapshot_dict: dict) -> tuple[float, tuple[ColumnDrift, ...]]:
    """Read Evidently's result dict: {"metrics": [{"config": {"type": ...}, "value": ...}, ...]}."""
    share: float | None = None
    columns: list[ColumnDrift] = []
    for metric in snapshot_dict["metrics"]:
        config = metric["config"]
        kind = config["type"]
        if kind.endswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
        elif kind.endswith("ValueDrift"):
            method, threshold, score = config["method"], float(config["threshold"]), float(metric["value"])
            columns.append(
                ColumnDrift(config["column"], method, threshold, score, _is_drifted(method, score, threshold))
            )
    if share is None:
        raise ValueError("Evidently result has no DriftedColumnsCount metric")
    return share, tuple(columns)


def _threshold_changed(reference: pd.DataFrame, current: pd.DataFrame) -> bool:
    if "score_threshold" not in reference or "score_threshold" not in current or current.empty:
        return False
    return set(current["score_threshold"].unique()) != set(reference["score_threshold"].unique())


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: tuple[str, ...] = DRIFT_COLUMNS,
    drift_share: float = DEFAULT_DRIFT_SHARE,
    min_current_rows: int = MIN_CURRENT_ROWS,
):
    """Return (DriftResult, Evidently snapshot or None). The snapshot can be saved as HTML."""
    missing = [c for c in columns if c not in reference or c not in current]
    if missing:
        raise ValueError(f"Columns missing from reference or current data: {missing}")

    threshold_changed = _threshold_changed(reference, current)
    if len(current) < min_current_rows:
        result = DriftResult(STATUS_INSUFFICIENT, len(reference), len(current), 0.0, (), (), threshold_changed)
        return result, None

    cols = list(columns)
    definition = DataDefinition(numerical_columns=cols)
    report = Report([DriftedColumnsCount(columns=cols, drift_share=drift_share), *[ValueDrift(column=c) for c in cols]])
    snapshot = report.run(
        Dataset.from_pandas(current[cols].reset_index(drop=True), data_definition=definition),
        Dataset.from_pandas(reference[cols].reset_index(drop=True), data_definition=definition),
    )

    share, column_results = _parse(snapshot.dict())
    drifted = tuple(c.column for c in column_results if c.drifted)
    status = STATUS_DRIFT if share >= drift_share else STATUS_OK
    result = DriftResult(status, len(reference), len(current), share, drifted, column_results, threshold_changed)
    return result, snapshot
