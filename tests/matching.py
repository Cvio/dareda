"""Shared checks for "streaming matches offline"."""

import math
from collections.abc import Iterator
from typing import Any, NamedTuple

import numpy as np
import torch

# Cut sizes in frames. The last one is a fixed list of random sizes.
CHUNK_SIZES = {
    "1": [1],
    "2": [2],
    "3": [3],
    "7": [7],
    "random": np.random.default_rng(0).integers(1, 20, size=100).tolist(),
}


def real_stacks(converter: Any) -> dict[str, Any]:
    """Return the real model's six ConvNeXt stacks, by name."""
    return {
        "phone extractor": converter.frozen_modules["phone_extractor"].backbone,
        "vocoder prenet": converter.vocoder.prenet,
        "pitch estimator": converter.frozen_modules["pitch_estimator"].backbone,
        "vocoder pulse shapes": converter.vocoder.ir_generator,
        "vocoder noise levels": converter.vocoder.aperiodicity_generator,
        "vocoder post-filter": converter.vocoder.post_filter_generator,
    }


class Match(NamedTuple):
    """How close one streamed output came to its offline twin."""

    part: str  # Which part of the model was tested.
    dtype: str
    error: float  # The largest difference in any one value.
    limit: float  # The largest difference allowed.
    snr: float  # Signal compared with error, in decibels.

    @property
    def share_of_limit(self) -> float:
        return self.error / self.limit


# Every match in this test run. conftest.py prints the worst ones at the end.
largest_errors: list[Match] = []


class CodebookMargin(NamedTuple):
    """How close the codebook came to picking a different entry, on one clip."""

    clip: str
    dtype: str
    smallest_gap: float  # Between the scores of the 4th and 5th nearest entries.
    used: float  # The largest share of a frame's own gap that rounding used up.


codebook_margins: list[CodebookMargin] = []


def cut(frames: torch.Tensor, sizes: list[int]) -> Iterator[torch.Tensor]:
    """Cut [batch, channels, frames] into chunks, going around `sizes`."""
    start = count = 0
    while start < frames.size(2):
        size = sizes[count % len(sizes)]
        yield frames[:, :, start : start + size]
        start += size
        count += 1


def assert_matches(part: str, streamed: torch.Tensor, offline: torch.Tensor) -> None:
    """Check the tolerances of decision D26, and record the largest error."""
    assert streamed.shape == offline.shape
    assert streamed.dtype == offline.dtype
    peak = offline.abs().max().item()
    assert peak > 0, "comparing silence proves nothing"

    error = (streamed - offline).double()
    error_power = error.square().mean().item()
    signal_power = offline.double().square().mean().item()
    exact = offline.dtype == torch.float64
    match = Match(
        part=part,
        dtype="float64" if exact else "float32",
        error=error.abs().max().item(),
        limit=1e-9 if exact else 1e-4 * peak,
        snr=10 * math.log10(signal_power / error_power) if error_power else math.inf,
    )
    largest_errors.append(match)
    assert match.error <= match.limit, match
    if not exact:
        assert match.snr >= 60, match
