"""docs/COMMANDS.md must match the current --help of every script in tools/."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools" / "make_commands_doc.py"


@pytest.fixture(scope="module")
def generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_commands_doc", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_commands_doc_matches_every_scripts_help(generator: ModuleType) -> None:
    written = (ROOT / "docs" / "COMMANDS.md").read_text(encoding="utf-8")
    assert written == generator.build(), (
        "docs/COMMANDS.md is out of date. "
        "Run: uv run python tools/make_commands_doc.py"
    )


def test_commands_doc_covers_every_script(generator: ModuleType) -> None:
    scripts = {path.name for path in (ROOT / "tools").glob("*.py")}
    assert set(generator.PURPOSE) == scripts
