"""Tests that README.md stays true: its paths, its links, and its phase list."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"

# Paths that a reader makes during the setup or by running a tool. They are not in
# Git, so they may be missing. Anything else must exist.
MADE_BY_THE_READER = {
    "../beatrice-trainer",
    "../beatrice-trainer/assets/pretrained",
    "models",
    "models/pretrained",
    "models/listening",
    "my_voice.wav",
    "converted.wav",
}

# These have a slash, but are not paths in this repo.
NOT_PATHS = {"Cvio/dareda", "assets/pretrained"}

FILE_ENDING = re.compile(r"\.(md|py|toml|wav|json|lock|txt)$")


def links(text: str) -> set[str]:
    """Return the target of every link to a file."""
    targets = re.findall(r"\]\(([^)]+)\)", text)
    return {t.split("#")[0] for t in targets if not t.startswith(("http", "#"))}


def paths(text: str) -> set[str]:
    """Return everything in `code` or in a command that looks like a path."""
    commands = re.findall(r"```\w*\n(.*?)```", text, flags=re.DOTALL)
    without_commands = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    code = commands + re.findall(r"`([^`]+)`", without_commands)
    found = set()
    for piece in " ".join(code).split():
        piece = piece.strip("\"'").rstrip(".,;:/*")
        if "://" in piece or piece.startswith("-") or "<" in piece:
            continue
        if "/" in piece or FILE_ENDING.search(piece):
            found.add(piece)
    return found


def missing(found: set[str]) -> set[str]:
    allowed = MADE_BY_THE_READER | NOT_PATHS
    return {path for path in found - allowed if not (ROOT / path).exists()}


def test_the_path_check_notices_a_path_that_is_gone() -> None:
    text = "See [a](docs/gone.md) and `tools/gone.py`.\n```bash\nrun x/gone.txt\n```"
    assert missing(links(text) | paths(text)) == {
        "docs/gone.md",
        "tools/gone.py",
        "x/gone.txt",
    }


def test_every_path_and_link_in_the_readme_exists() -> None:
    text = README.read_text(encoding="utf-8")
    found = links(text) | paths(text)
    assert len(found) > 15
    assert missing(found) == set()


def test_the_readme_gives_a_status_for_every_phase_of_the_plan() -> None:
    plan = (ROOT / "docs" / "PLAN.md").read_text(encoding="utf-8")
    phases = re.findall(r"^## Phase (\w+):", plan, flags=re.MULTILINE)
    rows = re.findall(r"^\| (\d\w?) \|", README.read_text("utf-8"), flags=re.MULTILINE)
    assert len(phases) >= 8
    assert rows == phases


def test_the_docs_map_links_every_document() -> None:
    documents = {f"docs/{file.name}" for file in (ROOT / "docs").glob("*.md")}
    assert documents | {"CLAUDE.md"} <= links(README.read_text(encoding="utf-8"))
