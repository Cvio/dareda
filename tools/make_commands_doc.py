"""Write docs/COMMANDS.md from the --help of every script in tools/.

Example: uv run python tools/make_commands_doc.py

A test fails when docs/COMMANDS.md no longer matches the scripts. Then run this.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "COMMANDS.md"

# Every script, in the order a newcomer needs them, with when to use it.
PURPOSE = {
    "fetch_models.py": "Once, after cloning: download the model files.",
    "convert.py": "Convert a WAV file with the reference.",
    "live_demo.py": "Hear your voice converted, live. Wear headphones.",
    "run_tests.py": "Before a commit or a push: run the tests on every Python version.",
    "make_fixtures.py": "Only when a test file has to be made again.",
    "make_commands_doc.py": "After you change a script's arguments: update this page.",
}

HEADER = """# Commands

## BLUF

Every script in `tools/`, with all its arguments. Run each one from the repo folder, \
with `uv run python tools/<name>.py`.
This page is made from each script's `--help` by `tools/make_commands_doc.py`. \
Don't edit it by hand: a test checks that it matches.

## Outline

{outline}
"""


def help_text(script: str) -> str:
    """Return a script's --help, the same on every machine."""
    environment = {**os.environ, "COLUMNS": "80", "NO_COLOR": "1", "PYTHON_COLORS": "0"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / script), "--help"],
        capture_output=True,
        text=True,
        env=environment,
        check=True,
    )
    return result.stdout.strip()


def build() -> str:
    """Return the whole text of docs/COMMANDS.md."""
    outline = "\n".join(f"- **`{name}`:** {why}" for name, why in PURPOSE.items())
    parts = [HEADER.format(outline=outline)]
    for name, why in PURPOSE.items():
        parts.append(f"## {name}\n\n{why}\n\n```text\n{help_text(name)}\n```\n")
    return "\n".join(parts)


def main() -> None:
    argparse.ArgumentParser(
        description="Write docs/COMMANDS.md from every script's --help."
    ).parse_args()
    OUTPUT.write_text(build(), encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
