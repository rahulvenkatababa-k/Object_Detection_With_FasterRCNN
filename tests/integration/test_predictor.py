import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from object_detection_with_fasterrcnn.components.model_factory import build_model
from object_detection_with_fasterrcnn.constants import NUM_CLASSES
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.inference.predictor import Detection, Predictor

TINY_MODEL = {"min_size": 64, "max_size": 96}


@pytest.fixture(scope="module")
def model_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real checkpoint in the training stage's format (random weights, tiny input size)."""
    torch.manual_seed(0)
    model = build_model("mobilenet_v3_large_fpn", NUM_CLASSES, pretrained=False, **TINY_MODEL)
    path = tmp_path_factory.mktemp("model") / "best_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "backbone": "mobilenet_v3_large_fpn",
            "num_classes": NUM_CLASSES,
            "model_kwargs": TINY_MODEL,
        },
        path,
    )
    return path


def _image(height: int = 48, width: int = 64) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, size=(height, width, 3), dtype=np.uint8)


@pytest.mark.slow
def test_predict_returns_sorted_detections_within_image(model_file: Path) -> None:
    predictor = Predictor(model_file, score_threshold=0.0)

    detections = predictor.predict(_image())

    assert all(isinstance(d, Detection) for d in detections)
    scores = [d.score for d in detections]
    assert scores == sorted(scores, reverse=True)
    for d in detections:
        x1, y1, x2, y2 = d.box
        assert 0 <= x1 <= x2 <= 64 and 0 <= y1 <= y2 <= 48
        assert isinstance(d.score, float) and isinstance(x1, float)  # plain Python, not tensors


@pytest.mark.slow
def test_threshold_filters_detections(model_file: Path) -> None:
    everything = Predictor(model_file, score_threshold=0.0).predict(_image())
    strict = Predictor(model_file, score_threshold=0.5).predict(_image())

    assert all(d.score >= 0.5 for d in strict)
    assert len(strict) <= len(everything)


@pytest.mark.slow
def test_predict_is_deterministic(model_file: Path) -> None:
    predictor = Predictor(model_file, score_threshold=0.0)
    assert predictor.predict(_image()) == predictor.predict(_image())


@pytest.mark.parametrize("threshold", [-0.1, 1.5, float("nan")])
def test_invalid_threshold_raises(model_file: Path, threshold: float) -> None:
    with pytest.raises(CustomException, match="score_threshold"):
        Predictor(model_file, score_threshold=threshold)


def test_missing_model_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CustomException):
        Predictor(tmp_path / "missing.pt", score_threshold=0.5)


def test_predictor_imports_only_runtime_dependencies() -> None:
    """The API image ships only runtime deps: importing the predictor must not pull in training tools."""
    code = (
        "import sys\n"
        "import object_detection_with_fasterrcnn.inference.predictor\n"
        "loaded = [m for m in ('mlflow', 'dvc', 'albumentations') if m in sys.modules]\n"
        "assert not loaded, f'training-only modules imported: {loaded}'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
