"""Tests for the golden reference: one offline conversion that repeats exactly."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
from beatrice_ref import vocoder
from beatrice_ref.convert import convert, limited_history
from beatrice_ref.files import read_clip
from beatrice_ref.upstream import load_trainer
from dareda.noise import Stream, noise
from matching import CLIPS_FOLDER


@pytest.fixture(autouse=True)
def restore_torch_settings() -> Iterator[None]:
    """Keep a failing test from changing PyTorch's settings for the next one."""
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(False)
    torch.backends.mkldnn.enabled = True


def buzz(samples: int) -> np.ndarray:
    """A simple voice-like sound at 150 Hz, for tests that need any audio."""
    phase = 2 * np.pi * 150 * np.arange(samples) / 16000
    harmonics = [np.sin(k * phase) / k for k in range(1, 15)]
    return (0.1 * np.sum(harmonics, axis=0)).astype(np.float32)


def test_converting_twice_gives_identical_output(converter: Any) -> None:
    first = convert(converter, buzz(16000), seed=0)
    second = convert(converter, buzz(16000), seed=0)

    assert np.abs(first).max() > 0.01
    np.testing.assert_array_equal(first, second)


def test_thread_count_does_not_change_the_output(converter: Any) -> None:
    outputs = []
    for threads in (1, 2, 8):
        torch.set_num_threads(threads)
        outputs.append(convert(converter, buzz(16000), seed=0))

    np.testing.assert_array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(outputs[0], outputs[2])


@pytest.mark.parametrize("crashes", [False, True])
@pytest.mark.parametrize("caller_mode", ["default", "warn", "error"])
def test_convert_puts_back_everything_it_changes(
    converter: Any, caller_mode: str, crashes: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args: object, **kwargs: object) -> None:
        raise RuntimeError("crash inside the model")

    trainer = load_trainer()
    original_functions = trainer.overlap_add, trainer.generate_noise
    torch.set_num_threads(3)
    torch.set_deterministic_debug_mode(caller_mode)
    assert torch.backends.mkldnn.enabled

    if crashes:
        monkeypatch.setattr(converter, "forward", crash)
        with pytest.raises(RuntimeError, match="crash inside the model"):
            convert(converter, buzz(16000), seed=0, history_frames=100)
    else:
        convert(converter, buzz(16000), seed=0, history_frames=100)

    assert torch.get_num_threads() == 3
    assert torch.get_deterministic_debug_mode() == ["default", "warn", "error"].index(
        caller_mode
    )
    assert torch.backends.mkldnn.enabled
    assert (trainer.overlap_add, trainer.generate_noise) == original_functions


def test_convert_matches_the_untouched_trainer(
    converter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = buzz(16000)
    result = convert(converter, audio, seed=7)

    # The trainer draws its starting phase first, then its breathy noise.
    draws = [
        noise(7, Stream.PHASE, start=0, count=1),
        noise(7, Stream.APERIODIC, start=0, count=101 * 240)[None],
    ]
    monkeypatch.setattr(torch, "rand", lambda *_, **__: torch.from_numpy(draws.pop(0)))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    with torch.inference_mode():
        expected = converter(
            torch.from_numpy(audio)[None, None],
            torch.tensor([0]),
            torch.tensor([0.0]),
            torch.tensor([0.0]),
        )

    assert draws == []
    np.testing.assert_array_equal(result, expected[0, 0].numpy())


def test_noise_seed_changes_the_output(converter: Any) -> None:
    first = convert(converter, buzz(16000), seed=0)
    second = convert(converter, buzz(16000), seed=1)
    assert np.abs(first - second).max() > 1e-3


@pytest.mark.parametrize(
    ("input_samples", "output_samples"),
    [(16000, 24000), (16001, 24000), (16159, 24000), (16160, 24240), (800, 1200)],
)
def test_output_has_240_samples_for_each_whole_input_frame(
    converter: Any, input_samples: int, output_samples: int
) -> None:
    assert convert(converter, buzz(input_samples), seed=0).shape == (output_samples,)


def test_leftover_samples_are_ignored(converter: Any) -> None:
    whole_frames = convert(converter, buzz(16000), seed=0)
    with_leftover = convert(converter, buzz(16159), seed=0)
    np.testing.assert_array_equal(with_leftover, whole_frames)


def test_clip_shorter_than_five_frames_is_rejected(converter: Any) -> None:
    with pytest.raises(ValueError, match="at least 800 samples"):
        convert(converter, buzz(799), seed=0)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_history_limit_hides_older_frames_from_attention(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    stack = load_trainer().ConvNeXtStack(8, 8, 16, 1, 0, 1, 1, use_mha=True)
    stack.eval().to(dtype)
    frames = torch.randn(1, 8, 80, dtype=dtype)
    before = stack(frames)

    used = []
    with limited_history(stack, frames=40):
        output = stack(frames)[:, :, 70]
        for i in range(80):
            changed = frames.clone()
            changed[:, :, i] += 1
            if not torch.equal(stack(changed)[:, :, 70], output):
                used.append(i)

    # Every 4th frame, 10 in all, ending with frame 70 itself.
    assert used == [34, 38, 42, 46, 50, 54, 58, 62, 66, 70]
    assert torch.equal(stack(frames), before), "the limit must end with the block"


def test_convert_can_limit_its_history(converter: Any) -> None:
    audio = buzz(16000 * 2)  # 200 frames.
    unlimited = convert(converter, audio, seed=0)
    long_enough = convert(converter, audio, seed=0, history_frames=200)
    short = convert(converter, audio, seed=0, history_frames=100)

    np.testing.assert_allclose(long_enough, unlimited, atol=1e-5)
    # Frame 100 is the first with more history than the limit allows. The vocoder
    # looks 2.5 frames ahead, so the output first changes at frame 97.5.
    same = 97 * 240 + 120
    np.testing.assert_allclose(short[:same], unlimited[:same], atol=1e-5)
    assert np.abs(short - unlimited).max() > 1e-3
    # And the limit is gone again afterwards.
    np.testing.assert_array_equal(convert(converter, audio, seed=0), unlimited)


def loudest_repeat(audio: np.ndarray) -> float:
    """Return the pitch of a steady sound at 24 kHz, in Hz.

    It finds the shortest shift, from 2.5 ms to 16 ms, at which the sound nearly
    repeats itself.
    """
    middle = audio[6000:18000].astype(np.float64)
    shifts = np.arange(60, 385)
    match = np.array([np.corrcoef(middle[:-s], middle[s:])[0, 1] for s in shifts])
    peaks = (match[1:-1] > match[:-2]) & (match[1:-1] > match[2:])
    good = peaks & (match[1:-1] > 0.9 * match.max())
    return 24000 / shifts[1:-1][good][0]


@pytest.mark.parametrize(("semitones", "pitch"), [(0, 150), (12, 300), (-12, 75)])
def test_pitch_shift_moves_the_pitch_by_semitones(
    converter: Any, semitones: float, pitch: float
) -> None:
    output = convert(converter, buzz(16000), seed=0, pitch_shift=semitones)
    assert loudest_repeat(output) == pytest.approx(pitch, rel=0.02)


def test_higher_formant_shift_makes_a_brighter_sound(converter: Any) -> None:
    def brightness(formant_shift: float) -> float:
        output = convert(converter, buzz(16000), seed=0, formant_shift=formant_shift)
        power = np.abs(np.fft.rfft(output[6000:18000])) ** 2
        frequencies = np.fft.rfftfreq(12000, 1 / 24000)
        return float((power * frequencies).sum() / power.sum())

    assert brightness(-2.0) < brightness(0.0) < brightness(2.0)


def test_settings_of_zero_change_nothing(converter: Any) -> None:
    audio = buzz(16000)
    zeros = convert(converter, audio, seed=0, pitch_shift=0.0, formant_shift=0.0)
    np.testing.assert_array_equal(zeros, convert(converter, audio, seed=0))


@pytest.mark.parametrize("formant_shift", [-2.5, 2.5, 0.25])
def test_formant_shift_outside_the_trained_steps_is_rejected(
    converter: Any, formant_shift: float
) -> None:
    # The model learned 9 steps: -2 to +2 semitones, half a semitone apart.
    with pytest.raises(ValueError, match="formant shift"):
        convert(converter, buzz(16000), seed=0, formant_shift=formant_shift)


def test_silent_start_is_the_same_as_60_ms_of_silence_cut_off_again(
    converter: Any,
) -> None:
    audio = buzz(16000)
    with_silence = np.concatenate([np.zeros(960, dtype=np.float32), audio])
    expected = convert(converter, with_silence, seed=0)[1440:]
    actual = convert(converter, audio, seed=0, silent_start=True)
    # Not identical, because only the silent start uses the pitch table (D43).
    np.testing.assert_allclose(actual, expected, atol=1e-4 * np.abs(expected).max())


@pytest.mark.parametrize("pitch_shift", [0.0, 12.0, -12.0])
def test_silent_start_takes_the_pitch_from_the_table(
    converter: Any, pitch_shift: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    used = []
    original = vocoder.overlap_add

    def spy(*inputs: Any) -> torch.Tensor:
        used.append(inputs[3][0, ::240].double().numpy().copy())
        return original(*inputs)

    monkeypatch.setattr(vocoder, "overlap_add", spy)
    audio = read_clip(CLIPS_FOLDER / "low_speech.wav")[: 16000 * 4]
    for silent_start in (False, True):
        convert(
            converter, audio, 0, pitch_shift=pitch_shift, silent_start=silent_start
        )
    from_trainer, from_table = used

    def nearest_exact(hertz: np.ndarray) -> np.ndarray:
        numbers = np.round(96 * np.log2(hertz / 55))
        return (55 * 2 ** (numbers / 96)).astype(np.float32)

    assert len(set(from_table)) > 20
    np.testing.assert_array_equal(from_table, nearest_exact(from_table))
    # Without the silent start, the trainer's own rounding stays, golden files too.
    assert (from_trainer != nearest_exact(from_trainer)).any()


def test_silent_start_does_not_delay_the_output(converter: Any) -> None:
    audio = read_clip(CLIPS_FOLDER / "speech.wav")

    def loudness(silent_start: bool) -> np.ndarray:
        """Return the loudness of each 10 ms, in decibels."""
        output = convert(converter, audio, seed=0, silent_start=silent_start)
        power = (output.reshape(-1, 240) ** 2).mean(axis=1)
        return 10 * np.log10(power + 1e-8)

    without, with_silence = loudness(False), loudness(True)
    assert len(without) == len(with_silence)
    # Slide one over the other. They must line up best when not moved at all.
    shifts = range(-10, 11)
    match = [
        np.corrcoef(without[10:-10], np.roll(with_silence, s)[10:-10])[0, 1]
        for s in shifts
    ]
    assert shifts[int(np.argmax(match))] == 0
    assert max(match) > 0.98


def test_silent_start_makes_one_frame_enough(converter: Any) -> None:
    assert convert(converter, buzz(160), seed=0, silent_start=True).shape == (240,)
    with pytest.raises(ValueError, match="at least 160 samples"):
        convert(converter, buzz(159), seed=0, silent_start=True)
