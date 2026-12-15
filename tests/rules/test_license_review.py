"""Tests that docs/LICENSE_REVIEW.md lists everything a person has to check.

They make no judgment about any license. They only stop a new package or model file
from coming in unlisted.
"""

import re
from importlib.metadata import requires
from pathlib import Path

from beatrice_ref.model_files import (
    BASE_CHECKPOINT_FILE,
    PHONE_EXTRACTOR_FILE,
    PITCH_ESTIMATOR_FILE,
    PRETRAINED_FOLDER,
)
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REVIEW_FILE = Path(__file__).resolve().parents[2] / "docs" / "LICENSE_REVIEW.md"


def listed_items() -> set[str]:
    """Return every `name` in the first column of the tables."""
    items = set()
    for line in REVIEW_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("| "):
            items.update(re.findall(r"`([^`]+)`", line.split("|")[1]))
    return items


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


def test_every_shipped_package_is_listed() -> None:
    packages = shipped_packages()
    assert "numpy" in packages
    assert packages - listed_items() == set()


def test_every_model_file_is_listed() -> None:
    files = {PHONE_EXTRACTOR_FILE, PITCH_ESTIMATOR_FILE, BASE_CHECKPOINT_FILE}
    # Also anything else on this machine. The folder is missing on a fresh clone.
    if PRETRAINED_FOLDER.is_dir():
        files |= {file.name for file in PRETRAINED_FOLDER.iterdir()}
    assert files - listed_items() == set()
