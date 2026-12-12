"""Tests for noise by position: sample N always gets the same value."""

import numpy as np
import pytest
from dareda.noise import Stream, excitation, noise, starting_phase

# The published SplitMix64 example for seed 1234567:
# https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64
PUBLISHED_SEED = 1234567
PUBLISHED_INTEGERS = [
    6457827717110365317,
    3203168211198807973,
    9817491932198370423,
    4593380528125082431,
    16408922859458223821,
]


def test_noise_matches_published_splitmix64_values() -> None:
    # The spec keeps the top 24 of 64 bits, as a fraction from 0 up to 1.
    expected = [(integer >> 40) / 2**24 for integer in PUBLISHED_INTEGERS]
    assert noise(PUBLISHED_SEED, Stream.APERIODIC, start=0, count=5).tolist() == expected


def test_noise_is_the_same_however_it_is_cut() -> None:
    frame = 240
    total = 200 * frame
    whole = noise(0, Stream.APERIODIC, start=0, count=total)

    random_sizes = np.random.default_rng(0).integers(1, 2000, size=total)
    for sizes in ([frame], [2 * frame], [3 * frame], [7 * frame], random_sizes):
        chunks = []
        start = 0
        while start < total:
            size = int(sizes[len(chunks) % len(sizes)])
            count = min(size, total - start)
            chunks.append(noise(0, Stream.APERIODIC, start=start, count=count))
            start += count
        np.testing.assert_array_equal(np.concatenate(chunks), whole)


def test_noise_changes_with_the_seed() -> None:
    first = noise(0, Stream.APERIODIC, start=0, count=1000)
    second = noise(1, Stream.APERIODIC, start=0, count=1000)
    assert not np.any(first == second)


def test_noise_is_evenly_spread() -> None:
    values = noise(0, Stream.APERIODIC, start=0, count=1_000_000)

    assert values.dtype == np.float32
    assert values.min() >= 0.0
    assert values.max() < 1.0
    # Uniform noise has an average of 1/2 and a variance of 1/12.
    centered = values.astype(np.float64) - 0.5
    assert abs(centered.mean()) < 0.002
    assert abs(centered.var() * 12 - 1) < 0.005
    # Neighboring samples should be unrelated.
    assert abs(np.mean(centered[:-1] * centered[1:]) * 12) < 0.005


def test_each_stream_has_its_own_values() -> None:
    # Worked out from docs/NOISE_SPEC.md with plain Python integers, seed 0.
    aperiodic = noise(0, Stream.APERIODIC, start=0, count=3) * 2**24
    phase = noise(0, Stream.PHASE, start=0, count=3) * 2**24
    assert aperiodic.tolist() == [14819496, 7239838, 443485]
    assert phase.tolist() == [43600, 12412772, 16499146]


@pytest.mark.parametrize(("start", "count"), [(-1, 1), (2**62, 1), (2**62 - 1, 2)])
def test_noise_rejects_positions_outside_its_stream(start: int, count: int) -> None:
    # Outside its own block, a stream would read another stream's values.
    with pytest.raises(ValueError, match="position"):
        noise(0, Stream.APERIODIC, start, count)


def test_excitation_for_later_frames_continues_the_noise() -> None:
    whole = excitation(seed=0, first_frame=0, frames=60)
    later = excitation(seed=0, first_frame=50, frames=3)

    # Frames 50 to 52 start at 50 * 240 and need one extra hop at the end.
    assert later.shape == (960,)
    np.testing.assert_array_equal(later, whole[12000:12960])


def test_excitation_is_centered_on_zero() -> None:
    # The first aperiodic value for seed 0 in docs/NOISE_SPEC.md, minus one half.
    first = excitation(seed=0, first_frame=0, frames=1)[0]
    assert first == 14819496 / 2**24 - 0.5


def test_starting_phase_depends_only_on_the_seed() -> None:
    # The first phase value for seed 0 in docs/NOISE_SPEC.md.
    assert starting_phase(seed=0) == 43600 / 2**24
    assert starting_phase(seed=0) != starting_phase(seed=1)
