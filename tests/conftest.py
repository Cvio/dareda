"""Shared test setup."""

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from beatrice_ref.convert import convert
from beatrice_ref.load_model import PRETRAINED_FOLDER, load_converter
from beatrice_ref.files import read_clip
from matching import CLIPS_FOLDER, largest_errors, pick_margins, real_stacks



@pytest.fixture(scope="session")
def converter() -> Any:
    """The trainer's model with its real weights, loaded once for all tests."""
    if not PRETRAINED_FOLDER.is_dir():
        pytest.skip(
            "models/pretrained/ is missing. Run: uv run python tools/fetch_models.py"
        )
    return load_converter(PRETRAINED_FOLDER)


@pytest.fixture(scope="session")
def converters(converter: Any) -> dict[torch.dtype, Any]:
    """The real model in each number type. The float64 one is a separate copy."""
    exact = load_converter(PRETRAINED_FOLDER).double()
    # The trainer keeps these in a plain dict, so `double()` skips them.
    for module in exact.frozen_modules.values():
        module.double()
    return {torch.float32: converter, torch.float64: exact}


@pytest.fixture(scope="session")
def recorded_inputs(converter: Any) -> dict[tuple[str, str], torch.Tensor]:
    """What each real stack receives while `convert()` runs, by (stack, clip).

    Recorded on every test run, so these large arrays stay out of Git.
    """
    recorded = {}
    for clip in ("sung_scale", "speech"):
        hooks = []
        for name, stack in real_stacks(converter).items():

            def record(_: Any, inputs: Any, key: tuple[str, str] = (name, clip)) -> None:
                recorded[key] = inputs[0].clone()

            hooks.append(stack.register_forward_pre_hook(record))
        try:
            convert(converter, read_clip(CLIPS_FOLDER / f"{clip}.wav"), seed=0)
        finally:
            for hook in hooks:
                hook.remove()
    return recorded


@pytest.fixture
def one_thread() -> Iterator[None]:
    """Sharing tiny chunks between CPU threads makes these tests much slower."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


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
    if not pick_margins:
        return
    terminalreporter.section("picks: smallest gap to another choice")
    terminalreporter.line(f"{'pick, clip':<32} {'type':<8} {'gap':>8} {'used':>7}")
    closest = {}
    for margin in pick_margins:
        key = (margin.pick, margin.clip, margin.dtype)
        if key not in closest or margin.used > closest[key].used:
            closest[key] = margin
    for margin in closest.values():
        terminalreporter.line(
            f"{margin.pick + ', ' + margin.clip:<32} {margin.dtype:<8} "
            f"{margin.smallest_gap:8.1e} {margin.used:7.2%}"
        )
