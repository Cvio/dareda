"""Tests for the installed `dareda` package as a host app sees it."""

import subprocess
import sys


def test_dareda_reports_its_version() -> None:
    import dareda

    assert dareda.__version__ == "0.1.0"


def test_importing_dareda_does_not_load_pytorch() -> None:
    # A fresh process is needed: another test may have loaded PyTorch in this one.
    code = "import sys, dareda; print('torch' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
