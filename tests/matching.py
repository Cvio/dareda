"""Shared checks for "streaming matches offline"."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple
from unittest import mock

import numpy as np
import pytest
import torch
from beatrice_ref.files import read_clip
from dareda.noise import Stream, noise

# Cut sizes in frames. The last one is a fixed list of random sizes.
CHUNK_SIZES = {
    "1": [1],
    "2": [2],
    "3": [3],
    "7": [7],
    "random": np.random.default_rng(0).integers(1, 20, size=100).tolist(),
}



def chunk_cases() -> list[Any]:
    """Every chunk size, in float64 and float32, for a slow test.

    Three are run every day: random sizes in both types, and 1 frame in float64.
    The rest are marked `exhaustive`, and only the push run has them (D58).
    """
    cases = []
    for chunks in CHUNK_SIZES:
        for dtype in (torch.float64, torch.float32):
            everyday = chunks == "random" or (chunks == "1" and dtype == torch.float64)
            marks = () if everyday else pytest.mark.exhaustive
            name = f"{chunks}-{str(dtype).removeprefix('torch.')}"
            cases.append(pytest.param(chunks, dtype, marks=marks, id=name))
    return cases


CLIPS_FOLDER = Path(__file__).resolve().parent / "fixtures" / "clips"
CLIPS = [
    "speech",
    "low_speech",
    "sung_scale",
    "silence_then_voice",
    "speech_pause_speech",
]


def load_clips(dtype: torch.dtype) -> tuple[torch.Tensor, list[int]]:
    """Return all clips as one batch, and how many frames each clip has.

    Shorter clips get silence at the end.
    """
    clips = [torch.from_numpy(read_clip(CLIPS_FOLDER / f"{c}.wav")) for c in CLIPS]
    frames = [len(clip) // 160 for clip in clips]
    batch = torch.zeros(len(clips), 1, max(frames) * 160, dtype=dtype)
    for row, clip, count in zip(batch, clips, frames, strict=True):
        row[0, : count * 160] = clip[: count * 160]
    return batch, frames


@contextmanager
def exact_math(dtype: torch.dtype) -> Iterator[None]:
    """Let the trainer's code run in `dtype` from start to end.

    The trainer turns its signals into float32 before the final filter. In float64
    that would hide any error below 1e-7. So here, `x.float()` means `x.double()`.
    """
    if dtype == torch.float32:
        yield
        return
    torch.set_default_dtype(dtype)
    try:
        with mock.patch.object(torch.Tensor, "float", torch.Tensor.double):
            yield
    finally:
        torch.set_default_dtype(torch.float32)


@contextmanager
def our_noise(
    seed: int, frames: int, batch_size: int, dtype: torch.dtype
) -> Iterator[None]:
    """Give the trainer's untouched vocoder our noise instead of `torch.rand`."""
    # The trainer draws its starting phase first, then its breathy noise.
    draws = [
        noise(seed, Stream.PHASE, start=0, count=1),
        noise(seed, Stream.APERIODIC, start=0, count=(frames + 1) * 240),
    ]

    def rand(*_: Any, **__: Any) -> torch.Tensor:
        values = torch.from_numpy(draws.pop(0)).to(dtype)
        return values.repeat(batch_size, 1).squeeze(1)

    with mock.patch.object(torch, "rand", rand):
        yield
    assert draws == []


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


class PickMargin(NamedTuple):
    """How close a "pick the best" step came to another choice, on one clip."""

    pick: str  # What is picked.
    clip: str
    dtype: str
    smallest_gap: float  # Between the last accepted choice and the first rejected one.
    used: float  # The largest share of a frame's own gap that rounding used up.


pick_margins: list[PickMargin] = []


def assert_same_picks(
    pick: str,
    clip: str,
    streamed_picks: torch.Tensor,
    offline_picks: torch.Tensor,
    streamed_gap: torch.Tensor,
    offline_gap: torch.Tensor,
) -> None:
    """Check that every frame has the same picks, and record the margins.

    The picks have one row for each frame. A gap is the score of the last accepted
    choice minus the score of the first rejected one. Both gaps use the offline
    choices. A pick flips when rounding uses up the whole gap.
    """
    used = (streamed_gap - offline_gap).abs() / offline_gap
    pick_margins.append(
        PickMargin(
            pick=pick,
            clip=clip,
            dtype=str(offline_gap.dtype).removeprefix("torch."),
            smallest_gap=offline_gap.min().item(),
            used=used.max().item(),
        )
    )
    flipped = (streamed_picks != offline_picks).flatten(1).any(dim=1).nonzero()
    # A huge gap in a flipped frame means a bug, not rounding (decision D33).
    details = [
        f"frame {i}: gap {offline_gap[i].item():.1e}, "
        f"changed by {used[i].item():.1%} of it"
        for i in flipped.flatten().tolist()
    ]
    assert not details, f"{pick}, {clip}: {details}"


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
