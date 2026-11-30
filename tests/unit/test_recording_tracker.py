def test_records_params_and_tags(recording_tracker) -> None:
    recording_tracker.log_params({"lr": 0.01, "epochs": 5})
    recording_tracker.log_params({"seed": 42})  # second call merges, doesn't replace
    recording_tracker.set_tags({"stage": "training"})

    assert recording_tracker.params == {"lr": 0.01, "epochs": 5, "seed": 42}
    assert recording_tracker.tags == {"stage": "training"}


def test_records_metric_history_in_order(recording_tracker) -> None:
    for step, value in [(1, 0.3), (2, 0.4), (3, 0.35)]:
        recording_tracker.log_metric("val_map", value, step=step)
    recording_tracker.log_metric("best_val_map", 0.4)  # once, no step

    assert recording_tracker.metric_history("val_map") == [(1, 0.3), (2, 0.4), (3, 0.35)]
    assert recording_tracker.metric_history("best_val_map") == [(None, 0.4)]


def test_records_artifacts(recording_tracker, tmp_path) -> None:
    recording_tracker.log_artifact(tmp_path / "model.pt", artifact_path="model")
    recording_tracker.log_artifacts(tmp_path / "viz")

    assert recording_tracker.artifacts == [
        (str(tmp_path / "model.pt"), "model"),
        (str(tmp_path / "viz"), None),
    ]
