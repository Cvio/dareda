"""Run the tests on all supported Python versions, side by side (decision D36).

    uv run python tools/run_tests.py quick    the quick tests, on every version
    uv run python tools/run_tests.py commit   before a commit: also the slow tests,
                                              on the version we develop with
    uv run python tools/run_tests.py push     before a push: everything, everywhere,
                                              with the exhaustive tests too (D58)
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VERSIONS = ["3.11", "3.12", "3.13"]
MAIN_VERSION = "3.12"


def main() -> int:
    """Start one test run for each version, wait for all, and print the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("when", choices=["quick", "commit", "push"])
    when = parser.parse_args().when

    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        runs = []
        for version in VERSIONS:
            full = when == "push" or (when == "commit" and version == MAIN_VERSION)
            command = ["uv", "run", "--isolated", "--python", version, "pytest", "-q"]
            if not full:
                command += ["-m", "not slow"]
            elif when == "push":
                command += ["-m", ""]  # No filter, so the exhaustive tests run too.
            log = Path(folder) / f"{version}.txt"
            with log.open("wb") as output:
                process = subprocess.Popen(
                    command,
                    cwd=REPO,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    # Each run gets its own environment, so it needs real copies.
                    env={**os.environ, "UV_LINK_MODE": "copy"},
                )
            runs.append((version, "full" if full else "quick", process, log))

        all_passed = True
        for version, kind, process, log in runs:
            passed = process.wait() == 0
            all_passed = all_passed and passed
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            print(f"== Python {version}, {kind}: {'passed' if passed else 'FAILED'}")
            # The full report of a failure, or of the run that has the error tables.
            show_all = not passed or version == MAIN_VERSION
            print("\n".join(lines if show_all else lines[-1:]))

    minutes = (time.monotonic() - start) / 60
    print(f"{'All passed' if all_passed else 'SOME FAILED'} in {minutes:.1f} minutes.")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
