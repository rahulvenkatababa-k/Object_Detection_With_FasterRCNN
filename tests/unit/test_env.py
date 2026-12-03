import os
from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.utils.env import load_env_file

KEY = "ODFR_TEST_ENV_VALUE"  # a name no real setting uses


@pytest.fixture(autouse=True)
def clean_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(KEY, raising=False)
    yield
    os.environ.pop(KEY, None)  # load_dotenv writes os.environ directly, so clean up after it


def test_loads_values_from_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"{KEY}=from-file\n", encoding="utf-8")

    assert load_env_file(env_file) is True
    assert os.environ[KEY] == "from-file"


def test_existing_environment_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY, "from-ci")
    env_file = tmp_path / ".env"
    env_file.write_text(f"{KEY}=from-file\n", encoding="utf-8")

    load_env_file(env_file)

    assert os.environ[KEY] == "from-ci"  # a stray .env never overrides real secrets


def test_missing_file_is_fine(tmp_path: Path) -> None:
    assert load_env_file(tmp_path / "missing.env") is False
    assert KEY not in os.environ
