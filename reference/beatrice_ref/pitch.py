"""The trainer's pitch feature code, ready for streaming, and the table of pitches.

Adapted from `extract_pitch_features` in `beatrice_trainer/__main__.py`, trainer
lines 1161 to 1240 (license text: LICENSE-beatrice-trainer). The math is unchanged.
There are three differences:

- The caller supplies the samples around each frame, instead of 200 silent samples
  being added on each side.
- The caller supplies the spectrum of the frame before, so a chunk can go on where
  the last one ended.
- One check is left out (decision D34). It stopped the program on very loud audio,
  although the next line already repairs what it checks for.
"""

import torch

FRAME_SAMPLES = 160  # Input samples in one 10 ms frame, at 16 kHz.
WINDOW = 560  # Each frame is measured over 35 ms: 200 samples + 160 + 200.
LONGEST_PERIOD = 256  # The longest repeat it looks for: 16 ms, or 62.5 Hz.
COMPARED = WINDOW - LONGEST_PERIOD  # Samples compared to find a repeat: 19 ms.
BINS = 64  # How many frequencies are kept: up to about 1.8 kHz.

LOWEST_PITCH = 55.0  # What pitch number 0 stands for, in Hz.
PITCHES_PER_OCTAVE = 96

# What each pitch number stands for, in Hz. The model uses numbers 1 to 447.
#
# The trainer works these out again for every frame. The last digit then depends on
# how many frames are computed together. The vocoder adds the pitch up over time, so
# even that tiny difference would grow without end (decision D43).
PITCH_TABLE = torch.tensor(
    [LOWEST_PITCH * 2 ** (number / PITCHES_PER_OCTAVE) for number in range(448)],
    dtype=torch.float32,
)


def nearest_in_table(hertz: torch.Tensor) -> torch.Tensor:
    """Swap each pitch for its table value, which fixes the last digit."""
    number = (PITCHES_PER_OCTAVE * torch.log2(hertz / LOWEST_PITCH)).round().long()
    return PITCH_TABLE[number]


def extract_pitch_features(
    samples: torch.Tensor, spectrum_before: torch.Tensor, warm_up: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure the frequencies, the repeats, and the loudness of each frame.

    samples: [batch, 400 + 160 * frames].
    spectrum_before: [batch, 64, 1], complex. The spectrum of the frame before the
        first one, or zeros if nothing came before it.
    warm_up: how many of the first frames come before the audio starts. The frame
        after them must see nothing before it, as offline.
    Returns, with one column for each frame:
        [batch, 192, frames], the strength of each frequency and how its phase moved,
        [batch, 256, frames], how much the sound differs from itself one period ago,
        [batch, 1, frames], the loudness (energy),
        [batch, 64, 1], the spectrum to pass in as `spectrum_before` next time.
    """
    # [batch, 560, frames]
    windows = samples.unfold(-1, WINDOW, FRAME_SAMPLES).transpose(-2, -1)

    # Complex [batch, 64, frames]
    spectrum = torch.fft.rfft(windows, n=WINDOW, dim=-2)[..., :BINS, :]
    log_strength = spectrum.abs().add(1e-5).log10()

    # How each frequency's phase moved since the frame before.
    remembered = spectrum.clone()
    remembered[..., :warm_up] = 0
    remembered = torch.cat([spectrum_before, remembered], dim=-1)
    phase_change = spectrum * remembered[..., :-1].conj()
    phase_change = phase_change / phase_change.abs().add(1e-5)
    frequency_features = torch.cat(
        [log_strength, phase_change.real, phase_change.imag], dim=-2
    )

    # Compare the newest 304 samples with the 304 samples one period earlier, for
    # every period up to 256. The result is the sum of the squared differences:
    # energy of one + energy of the other - 2 * their product.
    flipped = windows.flip((-2,))
    product = torch.fft.irfft(
        torch.fft.rfft(flipped, n=WINDOW, dim=-2)
        * torch.fft.rfft(windows[..., -COMPARED:, :], n=WINDOW, dim=-2),
        n=WINDOW,
        dim=-2,
    )[..., COMPARED:, :]
    running_energy = flipped.square().cumsum(-2)
    newest_energy = running_energy[..., COMPARED - 1 : COMPARED, :]
    earlier_energy = running_energy[..., COMPARED:, :] - running_energy[..., :-COMPARED, :]
    difference = (newest_energy + earlier_energy) - product * 2.0
    # Rounding can make this slightly negative. The trainer also stops here if it is
    # below -0.001, which happens on very loud audio. We only repair it.
    difference = difference.clamp(min=0.0)
    difference = (difference * (2.0 / COMPARED)).sqrt()

    cosine = torch.signal.windows.cosine(WINDOW, device=samples.device)[..., None]
    loudness = (windows * cosine).square().sum(-2, keepdim=True)
    loudness = loudness.clamp(min=1e-3).log10() * 0.5

    return frequency_features, difference, loudness, remembered[..., -1:]
