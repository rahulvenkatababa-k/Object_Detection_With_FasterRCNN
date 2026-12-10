import numpy as np
import pandas as pd
import pytest

from object_detection_with_fasterrcnn.monitoring.drift import (
    DRIFT_COLUMNS,
    STATUS_DRIFT,
    STATUS_INSUFFICIENT,
    STATUS_OK,
    _is_drifted,
    compute_drift,
)


def _frame(n: int, seed: int, **shift) -> pd.DataFrame:
    """Plausible feature records. shift={"brightness": -60} moves that column's mean."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "score_threshold": np.full(n, 0.5),
            "width": rng.normal(500, 100, n),
            "height": rng.normal(400, 80, n),
            "aspect_ratio": rng.normal(1.3, 0.2, n),
            "brightness": rng.normal(120, 20, n),
            "contrast": rng.normal(50, 10, n),
            "sharpness": rng.normal(300, 60, n),
            "count": rng.integers(0, 3, n).astype(float),
            "max_score": rng.uniform(0.5, 1.0, n),
            "mean_score": rng.uniform(0.5, 1.0, n),
        }
    )
    for column, delta in shift.items():
        df[column] = df[column] + delta
    return df


def test_same_distribution_is_ok():
    result, snapshot = compute_drift(_frame(200, seed=1), _frame(200, seed=2))
    assert result.status == STATUS_OK
    assert result.drift_share < 0.5
    assert snapshot is not None


def test_broad_shift_is_drift_and_names_the_columns():
    shifted = _frame(200, seed=2, brightness=-60, contrast=-25, sharpness=-200, count=2, max_score=-0.4)
    result, _ = compute_drift(_frame(200, seed=1), shifted)

    assert result.status == STATUS_DRIFT
    assert result.drift_share >= 0.5
    assert {"brightness", "contrast", "sharpness", "count", "max_score"} <= set(result.drifted_columns)


def test_single_column_shift_is_reported_but_not_an_alarm():
    result, _ = compute_drift(_frame(200, seed=1), _frame(200, seed=2, brightness=-60))

    assert result.status == STATUS_OK
    assert "brightness" in result.drifted_columns


def test_every_feature_column_gets_a_result():
    result, _ = compute_drift(_frame(100, seed=1), _frame(100, seed=2))
    assert tuple(c.column for c in result.columns) == DRIFT_COLUMNS


def test_drifted_columns_match_evidentlys_own_share():
    shifted = _frame(200, seed=2, brightness=-60, contrast=-25)
    result, _ = compute_drift(_frame(200, seed=1), shifted)
    assert len(result.drifted_columns) / len(DRIFT_COLUMNS) == pytest.approx(result.drift_share)


def test_too_few_current_rows_gives_no_verdict():
    result, snapshot = compute_drift(_frame(66, seed=1), _frame(10, seed=2))
    assert result.status == STATUS_INSUFFICIENT
    assert result.n_current == 10
    assert snapshot is None


def test_threshold_change_is_flagged_separately():
    current = _frame(100, seed=2)
    current["score_threshold"] = 0.7
    result, _ = compute_drift(_frame(100, seed=1), current)
    assert result.threshold_changed is True


def test_missing_column_is_a_clear_error():
    with pytest.raises(ValueError, match="sharpness"):
        compute_drift(_frame(50, seed=1), _frame(50, seed=2).drop(columns=["sharpness"]))


@pytest.mark.parametrize(
    ("method", "score", "threshold", "expected"),
    [
        ("K-S p_value", 0.01, 0.05, True),
        ("K-S p_value", 0.30, 0.05, False),
        ("Wasserstein distance (normed)", 0.40, 0.1, True),
        ("Jensen-Shannon distance", 0.03, 0.1, False),
    ],
)
def test_p_values_and_distances_point_in_opposite_directions(method, score, threshold, expected):
    assert _is_drifted(method, score, threshold) is expected


def test_report_can_be_saved_as_html(tmp_path):
    _, snapshot = compute_drift(_frame(100, seed=1), _frame(100, seed=2))
    out = tmp_path / "drift.html"
    snapshot.save_html(str(out))
    assert out.stat().st_size > 1000


def test_result_serialises_to_a_plain_dict():
    import json

    result, _ = compute_drift(_frame(100, seed=1), _frame(100, seed=2))
    json.dumps(result.to_dict())
