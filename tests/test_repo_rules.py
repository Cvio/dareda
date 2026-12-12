"""Tests for the Git rules that keep models and audio out of the repo."""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def is_ignored(path: str) -> bool:
    """Ask Git whether it would ignore `path`. The file need not exist."""
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        cwd=REPO_ROOT,
    )
    # Git returns 0 for ignored and 1 for not ignored. Anything else is an error.
    assert result.returncode in (0, 1), f"git check-ignore failed for {path}"
    return result.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "models/voice/manifest.json",
        "dist/dareda-0.1.0/README.md",
        "wheels/numpy.whl",
        ".venv/pyvenv.cfg",
        "checkpoint.pt",
        "checkpoint.pt.gz",
        "tests/fixtures/checkpoint.pt",
        "recording.wav",
        "tools/weights.bin",
        "phone_extractor.onnx",
    ],
)
def test_git_ignores_models_and_audio(path: str) -> None:
    assert is_ignored(path)


@pytest.mark.parametrize(
    "path",
    [
        "tests/fixtures/speech.wav",
        "tests/fixtures/noise.bin",
        "tests/fixtures/vocoder/prenet.onnx",
        "src/dareda/__init__.py",
    ],
)
def test_git_keeps_fixtures_and_source(path: str) -> None:
    assert not is_ignored(path)
