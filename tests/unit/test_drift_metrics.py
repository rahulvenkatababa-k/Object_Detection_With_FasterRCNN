from prometheus_client import generate_latest

from object_detection_with_fasterrcnn.monitoring.drift_metrics import JOB_NAME, build_registry, push_drift_metrics


def _summary(status="drift", drift_share=0.67, columns=None):
    if columns is None:
        columns = [
            {"column": "brightness", "drifted": True},
            {"column": "width", "drifted": False},
        ]
    return {
        "checked_at": "2026-12-10T10:00:00+00:00",
        "model_name": "gun-detector",
        "model_version": "1",
        "status": status,
        "drift_share": drift_share,
        "n_current": 29,
        "threshold_changed": False,
        "columns": columns,
    }


def _exposition(summary) -> str:
    return generate_latest(build_registry(summary)).decode()


LABELS = 'model_name="gun-detector",model_version="1"'


def test_drift_run_exposes_share_and_detected_flag():
    text = _exposition(_summary())
    assert f"gun_drift_share{{{LABELS}}} 0.67" in text
    assert f"gun_drift_detected{{{LABELS}}} 1.0" in text
    assert f"gun_drift_insufficient_data{{{LABELS}}} 0.0" in text
    assert f"gun_drift_current_rows{{{LABELS}}} 29.0" in text


def test_each_column_gets_its_own_flag():
    text = _exposition(_summary())
    assert f'gun_drift_column_drifted{{column="brightness",{LABELS}}} 1.0' in text
    assert f'gun_drift_column_drifted{{column="width",{LABELS}}} 0.0' in text


def test_last_success_timestamp_is_unix_seconds():
    from datetime import datetime

    from prometheus_client.parser import text_string_to_metric_families

    summary = _summary()
    families = {f.name: f for f in text_string_to_metric_families(_exposition(summary))}
    sample = families["gun_drift_last_success_timestamp_seconds"].samples[0]

    assert sample.value == datetime.fromisoformat(summary["checked_at"]).timestamp()
    assert sample.labels == {"model_name": "gun-detector", "model_version": "1"}


def test_ok_status_is_not_detected():
    text = _exposition(_summary(status="ok", drift_share=0.22))
    assert f"gun_drift_detected{{{LABELS}}} 0.0" in text


def test_insufficient_data_has_flag_and_no_column_series():
    text = _exposition(_summary(status="insufficient_data", drift_share=0.0, columns=[]))
    assert f"gun_drift_insufficient_data{{{LABELS}}} 1.0" in text
    assert "gun_drift_column_drifted{" not in text


def test_push_uses_the_job_name_gateway_and_window():
    calls = {}

    def fake_push(gateway, job, registry, grouping_key):
        calls.update(gateway=gateway, job=job, registry=registry, grouping_key=grouping_key)

    push_drift_metrics(_summary(), "pushgateway:9091", window="2h", push=fake_push)

    assert calls["gateway"] == "pushgateway:9091"
    assert calls["job"] == JOB_NAME
    assert calls["grouping_key"] == {"window": "2h"}
    assert "gun_drift_share" in generate_latest(calls["registry"]).decode()
