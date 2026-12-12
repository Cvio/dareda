"""Noise by position: sample N always gets the same value.

The full recipe, with example values, is in docs/NOISE_SPEC.md.
"""

from enum import IntEnum

import numpy as np

# The three constants of SplitMix64, a published random number recipe.
_STEP = np.uint64(0x9E3779B97F4A7C15)
_MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_2 = np.uint64(0x94D049BB133111EB)

# Each stream owns one block of positions, so two streams never share a value's
# position. At 24 kHz, one block lasts about six million years.
_POSITIONS_PER_STREAM = 2**62

HOP_LENGTH = 240  # Output samples in one 10 ms frame, at 24 kHz.


class Stream(IntEnum):
    """The separate kinds of randomness in the vocoder."""

    APERIODIC = 0  # The breathy noise, one value per output sample.
    PHASE = 1  # The starting phase of the pitch pulses.


def noise(seed: int, stream: Stream, start: int, count: int) -> np.ndarray:
    """Return `count` float32 values in [0, 1), for positions from `start` on.

    The same seed, stream, and position always give the same value.
    """
    if start < 0 or start + count > _POSITIONS_PER_STREAM:
        raise ValueError(f"position out of range: start={start}, count={count}")

    first = np.uint64(stream * _POSITIONS_PER_STREAM + start)
    positions = first + np.arange(count, dtype=np.uint64)

    # SplitMix64. Array math on uint64 wraps around at 2**64, as the recipe needs.
    bits = np.uint64(seed) + (positions + np.uint64(1)) * _STEP
    bits = (bits ^ (bits >> np.uint64(30))) * _MIX_1
    bits = (bits ^ (bits >> np.uint64(27))) * _MIX_2
    bits = bits ^ (bits >> np.uint64(31))

    # Keep the top 24 bits, the most that float32 can store exactly.
    return (bits >> np.uint64(40)).astype(np.float32) * np.float32(2.0**-24)


def excitation(seed: int, first_frame: int, frames: int) -> np.ndarray:
    """Return the raw breathy noise for a run of frames, as float32 in [-0.5, 0.5).

    There is one hop more than `frames`, because each frame's window covers two hops.
    """
    values = noise(
        seed,
        Stream.APERIODIC,
        start=first_frame * HOP_LENGTH,
        count=(frames + 1) * HOP_LENGTH,
    )
    return values - np.float32(0.5)


def starting_phase(seed: int) -> float:
    """Return where the voice starts in its pitch cycle, in [0, 1)."""
    return float(noise(seed, Stream.PHASE, start=0, count=1)[0])
