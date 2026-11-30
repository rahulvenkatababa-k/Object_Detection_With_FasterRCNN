from pathlib import Path

from object_detection_with_fasterrcnn.tracking.tracker import NullTracker


def test_null_tracker_accepts_every_call_and_does_nothing(tmp_path: Path) -> None:
    tracker = NullTracker()  # fails if NullTracker is still a Protocol

    # paths don't need to exist: a NullTracker never touches them
    tracker.log_params({"learning_rate": 0.01, "backbone": "resnet50_fpn"})
    tracker.log_metric("val_map", 0.41, step=1)
    tracker.log_metric("best_val_map", 0.41)  # no step
    tracker.log_artifact(tmp_path / "missing.pt", artifact_path="model")
    tracker.log_artifacts(tmp_path / "missing_dir")
    tracker.set_tags({"stage": "training"})

    assert not any(tmp_path.iterdir())
