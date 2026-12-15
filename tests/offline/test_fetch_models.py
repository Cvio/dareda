"""Tests for tools/fetch_models.py, with small fake files and no internet."""

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "fetch_models.py"


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_models", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def published(source: Path, name: str, content: bytes) -> str:
    """Put a file where the tool downloads from, and return its SHA-256."""
    (source / name).write_bytes(content)
    return hashlib.sha256(content).hexdigest()


@pytest.fixture
def source(tmp_path: Path) -> Path:
    folder = tmp_path / "hugging_face"
    folder.mkdir()
    return folder


def test_a_missing_file_is_downloaded(tool: ModuleType, source: Path) -> None:
    expected = published(source, "model.pt", b"weights")
    folder = source.parent / "models" / "pretrained"  # It does not exist yet.

    done = tool.fetch(folder, source.as_uri(), "model.pt", expected)

    assert done == "downloaded"
    assert (folder / "model.pt").read_bytes() == b"weights"


def test_a_good_file_is_left_alone(tool: ModuleType, source: Path) -> None:
    expected = hashlib.sha256(b"weights").hexdigest()
    folder = source.parent / "pretrained"
    folder.mkdir()
    (folder / "model.pt").write_bytes(b"weights")

    # The source folder is empty, so any download would fail.
    assert tool.fetch(folder, source.as_uri(), "model.pt", expected) == "already there"


def test_a_damaged_file_is_downloaded_again(tool: ModuleType, source: Path) -> None:
    expected = published(source, "model.pt", b"weights")
    folder = source.parent / "pretrained"
    folder.mkdir()
    (folder / "model.pt").write_bytes(b"weig")  # Cut off.

    assert tool.fetch(folder, source.as_uri(), "model.pt", expected) == "downloaded"
    assert (folder / "model.pt").read_bytes() == b"weights"


def test_a_wrong_download_leaves_no_file(tool: ModuleType, source: Path) -> None:
    published(source, "model.pt", b"something else")
    folder = source.parent / "pretrained"

    with pytest.raises(tool.WrongHash, match="model.pt"):
        tool.fetch(folder, source.as_uri(), "model.pt", "0" * 64)

    assert list(folder.iterdir()) == []


def test_it_fetches_the_files_the_model_tests_check(tool: ModuleType) -> None:
    from beatrice_ref.model_files import MODEL_SHA256

    assert tool.MODEL_SHA256 is MODEL_SHA256
    assert len(MODEL_SHA256) == 3
    assert tool.SOURCE.startswith("https://huggingface.co/fierce-cats/beatrice-trainer/")
    assert "f34836de014b86956096878aecb8d3b17feaaa0b" in tool.SOURCE
