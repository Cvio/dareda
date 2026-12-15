"""Tests that the docs stay true: their paths, links, phases, and decision numbers.

The history in docs/history/ is left out of the path check. Its paths are from the
time of writing.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "docs" / "history"
CURRENT_DOCS = sorted(
    file.relative_to(ROOT).as_posix()
    for file in [
        ROOT / "README.md",
        ROOT / "CLAUDE.md",
        ROOT / "reference" / "upstream" / "SOURCE.md",
        *(ROOT / "docs").glob("*.md"),
    ]
)

# A doc may name a file from one of these folders, without the folder.
SHORT_FOR = [
    "",
    "docs",
    "src/dareda",
    "tests",
    "tools",
    "tests/fixtures/clips",
    "reference/beatrice_ref",
    "reference/upstream",
    "reference/upstream/beatrice_trainer",
]

# These are not in Git. A reader makes them, a later phase does, or they are in the
# trainer download next to this repo.
NOT_THERE_YET = re.compile(
    r"\.\./beatrice-trainer.*|models(/.*)?|dist|wheels|\.venv|app"
    r"|examples(/dareda_demo\.py)?|dareda_demo\.py|(my_voice|converted|in|out)\.wav"
    r"|dareda-.*|assets/pretrained(/.*)?|~/\.claude/CLAUDE\.md"
)

# These have a slash or a file ending, but are not files of this repo.
NOT_PATHS = {"Cvio/dareda", "fierce-cats/beatrice-trainer", "1/sqrt"}

FILE_ENDING = re.compile(r"\w\.(md|py|toml|wav|json|lock|txt)$")


def read(file: str | Path) -> str:
    return (ROOT / file).read_text(encoding="utf-8")


def links(text: str) -> set[str]:
    """Return the target of every link to a file."""
    targets = re.findall(r"\]\(([^)]+)\)", text)
    return {t.split("#")[0] for t in targets if not t.startswith(("http", "#"))}


def paths(text: str) -> set[str]:
    """Return everything in `code` or in a command that looks like a path."""
    commands = re.findall(r"```\w*\n(.*?)```", text, flags=re.DOTALL)
    without_commands = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    code = commands + re.findall(r"`([^`\n]+)`", without_commands)
    found = set()
    for piece in re.split(r"[\s\"'()]+", " ".join(code)):
        piece = piece.rstrip(".,;:/*")
        if "://" in piece or piece.startswith("-") or "<" in piece or "*" in piece:
            continue
        if "/" in piece or FILE_ENDING.search(piece):
            found.add(piece)
    return found


def missing(doc: str, text: str) -> set[str]:
    """Return the links and paths in a doc that lead nowhere."""
    folder = (ROOT / doc).parent
    gone = {link for link in links(text) if not (folder / link).exists()}
    for path in paths(text) - NOT_PATHS:
        if NOT_THERE_YET.fullmatch(path):
            continue
        if not any((ROOT / start / path).exists() for start in SHORT_FOR):
            gone.add(path)
    return gone


def test_the_path_check_notices_a_path_that_is_gone() -> None:
    text = "See [a](gone.md) and `tools/gone.py`.\n```bash\nrun x/gone.txt\n```"
    expected = {"gone.md", "tools/gone.py", "x/gone.txt"}
    assert missing("docs/PLAN.md", text) == expected


@pytest.mark.parametrize("doc", CURRENT_DOCS)
def test_every_path_and_link_exists(doc: str) -> None:
    assert missing(doc, read(doc)) == set()


def test_the_readme_gives_a_status_for_every_phase_of_the_plan() -> None:
    phases = re.findall(r"^## Phase (\w+):", read("docs/PLAN.md"), flags=re.MULTILINE)
    rows = re.findall(r"^\| (\d\w?) \|", read("README.md"), flags=re.MULTILINE)
    assert len(phases) >= 8
    assert rows == phases


def test_a_reader_can_reach_every_current_doc_from_the_readme() -> None:
    reached, to_visit = set(), [ROOT / "README.md"]
    while to_visit:
        file = to_visit.pop()
        if file in reached or file.suffix != ".md" or HISTORY in file.parents:
            continue
        reached.add(file)
        text = file.read_text(encoding="utf-8")
        to_visit += [(file.parent / link).resolve() for link in links(text)]
    assert {ROOT / "CLAUDE.md", *(ROOT / "docs").glob("*.md")} <= reached


def test_every_decision_is_in_both_lists() -> None:
    listed = re.findall(r"^\| (D\d+) \|", read("docs/DECISIONS.md"), re.MULTILINE)
    full = re.findall(r"^## (D\d+):", read(HISTORY / "DECISIONS_FULL.md"), re.MULTILINE)
    assert listed == full == [f"D{number}" for number in range(1, len(full) + 1)]


def test_every_cited_decision_exists() -> None:
    listed = set(re.findall(r"^\| (D\d+) \|", read("docs/DECISIONS.md"), re.MULTILINE))
    files = [ROOT / doc for doc in CURRENT_DOCS] + [ROOT / "pyproject.toml"]
    for folder in ("src", "reference/beatrice_ref", "tools", "tests"):
        files += (ROOT / folder).rglob("*.py")
    cited = set()
    for file in files:
        cited |= set(re.findall(r"\bD[1-9]\d?\b", file.read_text(encoding="utf-8")))
    assert len(cited) > 15
    assert cited - listed == set()
