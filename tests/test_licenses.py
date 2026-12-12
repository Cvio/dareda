"""Tests that docs/LICENSES.md covers everything we may ship."""

from importlib.metadata import requires
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

LICENSES_FILE = Path(__file__).resolve().parent.parent / "docs" / "LICENSES.md"

VERDICTS = {"OK", "ASK FIRST", "NO"}

# Every file in the trainer's assets/pretrained/ folder at the pinned commit.
PRETRAINED_FILES = [
    "122_checkpoint_03000000.pt",
    "104_3_checkpoint_00300000.pt",
    "151_checkpoint_libritts_r_200_02750000.pt.gz",
]


def license_rows() -> dict[str, list[str]]:
    """Return each table row that starts with a `name`, as name -> other cells."""
    rows = {}
    for line in LICENSES_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("| `"):
            name, *cells = [cell.strip() for cell in line.strip("|").split("|")]
            rows[name.strip("`")] = cells
    return rows


def shipped_packages() -> set[str]:
    """Return every package a `dareda` install brings, directly or indirectly."""
    found: set[str] = set()
    to_visit = ["dareda"]
    while to_visit:
        for line in requires(to_visit.pop()) or []:
            requirement = Requirement(line)
            # Skip optional extras and packages meant for other systems.
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            name = canonicalize_name(requirement.name)
            if name not in found:
                found.add(name)
                to_visit.append(name)
    return found


def test_every_shipped_package_has_a_license_row() -> None:
    missing = shipped_packages() - license_rows().keys()
    assert missing == set()


@pytest.mark.parametrize("name", PRETRAINED_FILES)
def test_every_pretrained_file_has_a_license_row(name: str) -> None:
    assert name in license_rows()


def test_every_license_row_has_valid_verdicts() -> None:
    # The last two cells of each row are the Team and Others verdicts.
    invalid = {
        name: cells[-2:]
        for name, cells in license_rows().items()
        if not set(cells[-2:]) <= VERDICTS
    }
    assert invalid == {}
