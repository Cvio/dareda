"""Shared test setup."""

from pathlib import Path
from typing import Any

import pytest
import torch
from beatrice_ref.convert import convert
from beatrice_ref.converter import PRETRAINED_FOLDER, load_converter
from beatrice_ref.files import read_clip
from matching import attention_free_stacks, largest_errors

CLIPS_FOLDER = Path(__file__).resolve().parent / "fixtures" / "clips"


@pytest.fixture(scope="session")
def converter() -> Any:
    """The trainer's model with its real weights, loaded once for all tests."""
    if not PRETRAINED_FOLDER.is_dir():
        pytest.skip("models/pretrained/ is missing. CLAUDE.md says how to get it.")
    return load_converter(PRETRAINED_FOLDER)


@pytest.fixture(scope="session")
def recorded_inputs(converter: Any) -> dict[tuple[str, str], torch.Tensor]:
    """What each real stack receives while `convert()` runs, by (stack, clip).

    Recorded on every test run, so these large arrays stay out of Git.
    """
    recorded = {}
    for clip in ("sung_scale", "speech"):
        hooks = []
        for name, stack in attention_free_stacks(converter).items():

            def record(_: Any, inputs: Any, key: tuple[str, str] = (name, clip)) -> None:
                recorded[key] = inputs[0].clone()

            hooks.append(stack.register_forward_pre_hook(record))
        try:
            convert(converter, read_clip(CLIPS_FOLDER / f"{clip}.wav"), seed=0)
        finally:
            for hook in hooks:
                hook.remove()
    return recorded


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
