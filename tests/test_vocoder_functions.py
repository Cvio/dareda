"""Our two vocoder functions match the trainer's when given the same random values."""

import math
from collections.abc import Iterator

import pytest
import torch
from beatrice_ref import vocoder
from beatrice_ref.upstream import load_trainer

BATCH = 3
FRAMES = 20
HOP = 240
IR_LENGTH = 512


@pytest.fixture(autouse=True)
def repeatable_math() -> Iterator[None]:
    """Make PyTorch add numbers in a fixed order.

    Normally `overlap_add` splits its sum across CPU threads, and the order varies.
    Even the trainer's own version then differs from itself by about 3e-8.
    """
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


@pytest.mark.parametrize("delay", [0, 100])
def test_overlap_add_matches_trainer_exactly(delay: int) -> None:
    inputs = torch.Generator().manual_seed(0)
    spectrum_shape = (BATCH, IR_LENGTH // 2 + 1, FRAMES)
    ir_amp = torch.rand(spectrum_shape, generator=inputs)
    ir_phase = (torch.rand(spectrum_shape, generator=inputs) - 0.5) * math.tau
    window = torch.rand(IR_LENGTH, generator=inputs)
    # A new pitch in every frame, from 55 to 1055 Hz.
    pitch_by_frame = 55 + 1000 * torch.rand(BATCH, FRAMES, generator=inputs)
    pitch = pitch_by_frame.repeat_interleave(HOP, dim=1)

    torch.manual_seed(1)
    expected = load_trainer().overlap_add(ir_amp, ir_phase, window, pitch, HOP, delay)
    torch.manual_seed(1)
    initial_phase = torch.rand(BATCH)  # The same draw the trainer just made.

    result = vocoder.overlap_add(ir_amp, ir_phase, window, pitch, initial_phase, HOP, delay)

    assert expected.abs().max() > 0
    assert torch.equal(result, expected)


@pytest.mark.parametrize("delay", [0, 100])
def test_generate_noise_matches_trainer_exactly(delay: int) -> None:
    inputs = torch.Generator().manual_seed(0)
    aperiodicity = torch.randn(BATCH, HOP, FRAMES, generator=inputs)

    torch.manual_seed(1)
    expected_noise, expected_excitation = load_trainer().generate_noise(aperiodicity, delay)
    torch.manual_seed(1)
    # The same draw the trainer just made, including its one extra hop.
    excitation = torch.rand(BATCH, (FRAMES + 1) * HOP) - 0.5

    noise, trimmed_excitation = vocoder.generate_noise(aperiodicity, excitation, delay)

    assert expected_noise.abs().max() > 0
    assert torch.equal(noise, expected_noise)
    assert torch.equal(trimmed_excitation, expected_excitation)
