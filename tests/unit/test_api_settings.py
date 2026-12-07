import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from object_detection_with_fasterrcnn.api.settings import ApiSettings
from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException

VARS = ("MODEL_PATH", "SCORE_THRESHOLD", "DEVICE", "MAX_UPLOAD_BYTES")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in VARS:
        monkeypatch.delenv(name, raising=False)


def test_required_and_default_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "best_model.pt"))
    monkeypatch.setenv("SCORE_THRESHOLD", "0.5")

    settings = ApiSettings.from_env()

    assert settings.model_path == tmp_path / "best_model.pt"
    assert settings.score_threshold == 0.5
    assert settings.device == "cpu"
    assert settings.max_upload_bytes == 5 * 1024 * 1024


def test_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.pt"))
    monkeypatch.setenv("SCORE_THRESHOLD", "0.7")
    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "1024")

    settings = ApiSettings.from_env()

    assert (settings.score_threshold, settings.device, settings.max_upload_bytes) == (0.7, "cuda", 1024)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"SCORE_THRESHOLD": "0.5"}, "MODEL_PATH"),
        ({"MODEL_PATH": "m.pt"}, "SCORE_THRESHOLD"),
        ({"MODEL_PATH": "m.pt", "SCORE_THRESHOLD": "high"}, "SCORE_THRESHOLD"),
        ({"MODEL_PATH": "m.pt", "SCORE_THRESHOLD": "0.5", "MAX_UPLOAD_BYTES": "0"}, "MAX_UPLOAD_BYTES"),
        ({"MODEL_PATH": "m.pt", "SCORE_THRESHOLD": "0.5", "MAX_UPLOAD_BYTES": "lots"}, "MAX_UPLOAD_BYTES"),
    ],
)
def test_invalid_settings_name_the_variable(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected: str
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(CustomException, match=expected):
        ApiSettings.from_env()


def test_server_module_imports_without_settings() -> None:
    """uvicorn imports the module before startup; importing must not need MODEL_PATH yet."""
    import object_detection_with_fasterrcnn.api.server as server

    importlib.reload(server)  # re-run the module's top level with no env vars set
    assert server.app is not None


def test_server_applies_max_upload_bytes_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The limit in the environment must reach the handler, not just the settings object."""
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.pt"))
    monkeypatch.setenv("SCORE_THRESHOLD", "0.5")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "10")

    import object_detection_with_fasterrcnn.api.server as server

    importlib.reload(server)  # pick up the env whether you read it at import or at startup
    monkeypatch.setattr(server, "Predictor", lambda **kwargs: object())  # no real model needed

    with TestClient(server.app) as client:
        response = client.post("/v1/predict", files={"file": ("x.png", b"0" * 11, "image/png")})

    assert response.status_code == 413
