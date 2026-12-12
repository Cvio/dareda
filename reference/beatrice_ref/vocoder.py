"""The trainer's two random vocoder functions, with the randomness passed in.

Adapted from `beatrice_trainer/__main__.py` (MIT, see LICENSE-beatrice-trainer).
The math is unchanged. The only difference is that the caller supplies the random
values instead of PyTorch drawing them.

`overlap_add` only repeats to the last digit after
`torch.use_deterministic_algorithms(True)`. Otherwise CPU threads add the pulses in
a varying order, which moves results by about 3e-8. The trainer does the same.
"""

import math

import torch


def overlap_add(
    ir_amp: torch.Tensor,
    ir_phase: torch.Tensor,
    window: torch.Tensor,
    pitch: torch.Tensor,
    initial_phase: torch.Tensor,
    hop_length: int = 240,
    delay: int = 0,
    sample_rate: float = 24000.0,
) -> torch.Tensor:
    """Place one pulse at every pitch mark and add the overlapping pulses together.

    ir_amp, ir_phase: [batch, ir_length / 2 + 1, frames], each pulse as a spectrum.
    window: [ir_length].
    pitch: [batch, frames * hop_length], in Hz.
    initial_phase: [batch], where each voice starts in its pitch cycle, in [0, 1).
        The trainer draws this with `torch.rand`.
    Returns [batch, frames * hop_length].
    """
    batch_size, bins, frames = ir_amp.size()
    ir_length = (bins - 1) * 2
    assert ir_phase.size() == ir_amp.size()
    assert window.size() == (ir_length,)
    assert pitch.size() == (batch_size, frames * hop_length)
    assert initial_phase.size() == (batch_size,)
    assert 0 <= delay < ir_length

    # The phase counts pitch cycles. It climbs from 0 to 1, then wraps to 0.
    cycles_per_sample = pitch / sample_rate
    cycles_per_sample[:, 0] = initial_phase
    phase = (cycles_per_sample.double().cumsum(1) % 1.0).float()

    # A pitch mark is where the phase wraps, so the next value is lower.
    voice, sample = torch.nonzero(phase[:, :-1] > phase[:, 1:], as_tuple=True)
    # How far past `sample` the wrap happened, as a fraction of one sample.
    before_wrap = 1.0 - phase[voice, sample]
    fraction = before_wrap / (before_wrap + phase[voice, sample + 1])

    # Build one pulse per pitch mark, moved later by that fraction of a sample.
    frame = sample // hop_length
    frequency = torch.arange(bins, dtype=torch.float32)
    shift = frequency[None, :] * (-math.tau / ir_length) * fraction[:, None]
    spectrum = torch.polar(ir_amp[voice, :, frame], ir_phase[voice, :, frame] + shift)
    pulses = torch.fft.irfft(spectrum, n=ir_length, dim=1) * window

    # Add every pulse into the output, starting at its pitch mark.
    output = torch.zeros(batch_size, frames * hop_length + ir_length)
    positions = sample[:, None] + torch.arange(ir_length)
    voices = voice[:, None].expand(-1, ir_length)
    output.index_put_((voices.ravel(), positions.ravel()), pulses.ravel(), accumulate=True)
    return output[:, delay : delay - ir_length]


def generate_noise(
    aperiodicity: torch.Tensor, excitation: torch.Tensor, delay: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shape raw noise so each frame has the loudness the model asked for.

    aperiodicity: [batch, hop_length, frames], the loudness of each frequency.
    excitation: [batch, (frames + 1) * hop_length], raw noise in [-0.5, 0.5).
        It is one hop longer than the output, because each frame's window covers
        two hops. The trainer draws this with `torch.rand`.
    Returns the shaped noise and the matching excitation, both
    [batch, frames * hop_length].
    """
    batch_size, hop_length, frames = aperiodicity.size()
    window_length = 2 * hop_length
    assert excitation.size() == (batch_size, (frames + 1) * hop_length)
    assert 0 <= delay < hop_length

    # Split the noise into frequencies, one spectrum per frame, and scale each one.
    spectrum = torch.stft(
        excitation,
        n_fft=window_length,
        hop_length=hop_length,
        window=torch.ones(window_length),
        center=False,
        return_complex=True,
    )
    spectrum[:, 0, :] = 0.0
    spectrum[:, 1:, :] *= aperiodicity

    # Back to samples. Fade each window in and out, then add the overlaps.
    windows = torch.fft.irfft(spectrum, n=window_length, dim=1)
    windows *= torch.hann_window(window_length)[None, :, None]
    noise = torch.nn.functional.fold(
        windows,
        output_size=(1, (frames + 1) * hop_length),
        kernel_size=(1, window_length),
        stride=(1, hop_length),
    ).squeeze((1, 2))

    kept = slice(delay, delay - hop_length)
    return noise[:, kept], excitation[:, kept]
