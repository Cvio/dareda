"""Tests for the installed `dareda` package as a host app sees it."""

import re
import subprocess
import sys
from importlib.metadata import requires

IMPORT_EVERY_DAREDA_MODULE = """
import importlib, pkgutil, sys
import dareda
for module in pkgutil.walk_packages(dareda.__path__, "dareda."):
    importlib.import_module(module.name)
print("torch" in sys.modules)
"""


def test_dareda_reports_its_version() -> None:
    import dareda

    assert dareda.__version__ == "0.1.0"


def test_dareda_needs_only_numpy_and_onnx_runtime() -> None:
    # Whatever those two pull in comes along by itself. Anything else, such as the
    # sound card package of the live demo, must stay dev-only (D1). D56 may change
    # how the ONNX Runtime variant is chosen.
    lines = requires("dareda") or []
    names = {re.split(r"[^\w.-]", line, maxsplit=1)[0].lower() for line in lines}
    assert names == {"numpy", "onnxruntime"}


def test_importing_dareda_does_not_load_pytorch() -> None:
    # A fresh process is needed: another test may have loaded PyTorch in this one.
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_EVERY_DAREDA_MODULE],
        capture_output=True,
        text=True,
    )
    # An import of our dev-only reference also fails here: it isn't installed.
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
