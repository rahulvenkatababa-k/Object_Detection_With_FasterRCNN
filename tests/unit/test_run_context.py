import subprocess
from pathlib import Path

import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.tracking import run_context


class _FakeCompleted:
    """Stands in for subprocess.CompletedProcess: only .stdout is used."""

    def __init__(self, stdout: str) -> None:
        self.stdout = stdout


def _recording_run(stdout: str, calls: list):
    """Fake subprocess.run that remembers every command it was asked to run."""

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        return _FakeCompleted(stdout)

    return run


def _fake_run(stdout: str):
    return lambda *args, **kwargs: _FakeCompleted(stdout)


def _failing_run(*args, **kwargs):
    raise FileNotFoundError("git not installed")


def test_git_commit_in_this_repo() -> None:
    sha = run_context.get_git_commit()
    assert len(sha) == 40 and all(ch in "0123456789abcdef" for ch in sha)


def test_git_commit_runs_rev_parse_and_strips_newline(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(run_context.subprocess, "run", _recording_run("abc123\n", calls))

    assert run_context.get_git_commit() == "abc123"
    assert calls == [["git", "rev-parse", "HEAD"]]


@pytest.mark.parametrize(("stdout", "expected"), [("", "clean"), (" M src/x.py\n", "dirty")])
def test_git_state_runs_status_porcelain(monkeypatch: pytest.MonkeyPatch, stdout: str, expected: str) -> None:
    calls: list = []
    monkeypatch.setattr(run_context.subprocess, "run", _recording_run(stdout, calls))

    assert run_context.get_git_state() == expected
    assert calls == [["git", "status", "--porcelain"]]  # fails with the copied command


def test_git_commit_unknown_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_context.subprocess, "run", _failing_run)
    assert run_context.get_git_commit() == "unknown"


def test_git_commit_unknown_outside_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    def not_a_repo(*args, **kwargs):
        raise subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"])

    monkeypatch.setattr(run_context.subprocess, "run", not_a_repo)
    assert run_context.get_git_commit() == "unknown"


def test_git_state_unknown_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_context.subprocess, "run", _failing_run)
    assert run_context.get_git_state() == "unknown"


def test_file_sha256_stable_and_content_sensitive(tmp_path: Path) -> None:
    lock = tmp_path / "dvc.lock"
    lock.write_text("stage: a\n", encoding="utf-8")
    first = run_context.file_sha256(lock)

    assert first == run_context.file_sha256(lock)  # same content, same hash
    assert len(first) == 64

    lock.write_text("stage: b\n", encoding="utf-8")
    assert run_context.file_sha256(lock) != first  # one byte changed, different hash


def test_file_sha256_missing_file(tmp_path: Path) -> None:
    assert run_context.file_sha256(tmp_path / "nope.lock") == "unknown"


def test_git_state_limited_to_given_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(run_context.subprocess, "run", _recording_run("", calls))

    assert run_context.get_git_state(paths=["src", "params.yaml"]) == "clean"
    assert calls == [["git", "status", "--porcelain", "--", "src", "params.yaml"]]


def test_code_paths_cover_code_and_config_but_not_outputs() -> None:
    paths = set(run_context.CODE_PATHS)

    assert {"src", "config", "params.yaml", "dvc.yaml", "pyproject.toml", "uv.lock"} <= paths
    assert "dvc.lock" not in paths and "artifacts" not in paths  # modified by the pipeline itself


def test_require_tracking_uri_returns_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", " http://127.0.0.1:5000 ")
    assert run_context.require_tracking_uri() == "http://127.0.0.1:5000"


@pytest.mark.parametrize("value", [None, "", "   "])
def test_require_tracking_uri_fails_when_unset(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", value)

    with pytest.raises(CustomException, match="MLFLOW_TRACKING_URI"):
        run_context.require_tracking_uri()
