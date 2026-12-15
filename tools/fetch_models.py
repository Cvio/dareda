"""Download the three pretrained model files, and check their hashes.

Example: uv run python tools/fetch_models.py

They come from the pinned trainer commit on Hugging Face, about 175 MB in all.
A file that is already there, with the right hash, is not downloaded again.
This is for a development machine only (D5). Dareda itself never downloads anything.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from beatrice_ref.model_files import MODEL_SHA256, PRETRAINED_FOLDER

TRAINER_COMMIT = "f34836de014b86956096878aecb8d3b17feaaa0b"
SOURCE = (
    "https://huggingface.co/fierce-cats/beatrice-trainer/resolve/"
    f"{TRAINER_COMMIT}/assets/pretrained"
)


class WrongHash(Exception):
    """A downloaded file is not the published one."""


def sha256(file: Path) -> str:
    """Return the SHA-256 of a file, as 64 hex digits."""
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(folder: Path, source: str, name: str, expected: str) -> str:
    """Make sure `folder/name` exists with the expected hash.

    Returns "already there" or "downloaded". Raises WrongHash if the download is
    not the published file. Then nothing is left behind.
    """
    target = folder / name
    if target.is_file() and sha256(target) == expected:
        return "already there"

    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / (name + ".part")
    try:
        with urllib.request.urlopen(f"{source}/{name}") as response:
            with partial.open("wb") as output:
                while block := response.read(1 << 20):
                    output.write(block)
        actual = sha256(partial)
        if actual != expected:
            raise WrongHash(f"{name}: expected SHA-256 {expected}, got {actual}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return "downloaded"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the three pretrained model files, and check them."
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=PRETRAINED_FOLDER,
        help="where to put them (default: models/pretrained/)",
    )
    folder = parser.parse_args().folder

    print(f"Model files from the trainer, commit {TRAINER_COMMIT[:7]}:")
    for name, expected in MODEL_SHA256.items():
        print(f"  {name} ... ", end="", flush=True)
        try:
            done = fetch(folder, SOURCE, name, expected)
        except (OSError, WrongHash) as problem:
            print(f"FAILED\n    {problem}")
            return 1
        print(f"{done}, hash OK")
    print(f"All 3 files are in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
