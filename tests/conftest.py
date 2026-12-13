"""Shared test setup."""

from typing import Any

import pytest
from beatrice_ref.converter import PRETRAINED_FOLDER, load_converter
from matching import largest_errors


@pytest.fixture(scope="session")
def converter() -> Any:
    """The trainer's model with its real weights, loaded once for all tests."""
    if not PRETRAINED_FOLDER.is_dir():
        pytest.skip("models/pretrained/ is missing. CLAUDE.md says how to get it.")
    return load_converter(PRETRAINED_FOLDER)


def pytest_terminal_summary(terminalreporter: Any) -> None:
    """Print how close each "streaming matches offline" test came to its limit."""
    if not largest_errors:
        return
    terminalreporter.section("largest streaming errors")
    terminalreporter.line(f"{'part':<32} {'type':<8} {'error':>8} {'limit':>8} {'SNR':>7}")
    worst = {}
    for match in largest_errors:
        key = (match.part, match.dtype)
        if key not in worst or match.share_of_limit > worst[key].share_of_limit:
            worst[key] = match
    for match in worst.values():
        terminalreporter.line(
            f"{match.part:<32} {match.dtype:<8} {match.error:8.1e} "
            f"{match.limit:8.1e} {match.snr:4.0f} dB"
        )
