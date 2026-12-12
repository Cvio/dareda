"""Tests that our copy of the trainer is byte-for-byte the pinned original."""

import hashlib
import re
from pathlib import Path

import pytest

UPSTREAM = Path(__file__).resolve().parent.parent / "reference" / "upstream"

# Git blob IDs that Hugging Face lists for the pinned commit
# f34836de014b86956096878aecb8d3b17feaaa0b. We did not compute these ourselves.
PUBLISHED_GIT_IDS = {
    "beatrice_trainer/__main__.py": "270f53811bca1049b4cff1465c30c3de85b2b95c",
    "LICENSE": "f0167190baeb06d3e9265204d5392e263f822720",
    "README.md": "ea24157c54e185ba4ca17c385d344b73595fb61c",
    "pyproject.toml": "b44acfcb30a89586a25d708cbfcca89a0411fd35",
    "assets/README.md": "75c8c5eef3aa37a1d82cae2bebc965f41cca19ef",
}


def git_blob_id(data: bytes) -> str:
    """Return the ID Git gives a file: SHA-1 of a short header plus the bytes."""
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


@pytest.mark.parametrize("path", PUBLISHED_GIT_IDS)
def test_trainer_copy_matches_published_git_ids(path: str) -> None:
    data = (UPSTREAM / path).read_bytes()
    assert git_blob_id(data) == PUBLISHED_GIT_IDS[path]


def recorded_sha256() -> dict[str, str]:
    """Read the file hashes from the table in SOURCE.md."""
    text = (UPSTREAM / "SOURCE.md").read_text(encoding="utf-8")
    return dict(re.findall(r"^\| `(.+?)` \| `([0-9a-f]{64})` \|$", text, re.MULTILINE))


def test_trainer_copy_matches_recorded_sha256() -> None:
    files = [path for path in UPSTREAM.rglob("*") if path.is_file()]
    actual = {
        path.relative_to(UPSTREAM).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
        if path.name != "SOURCE.md" and "__pycache__" not in path.parts
    }
    assert actual == recorded_sha256()
