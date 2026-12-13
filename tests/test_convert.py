"""Tests for the golden reference: one offline conversion that repeats exactly."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
from beatrice_ref.convert import convert, limited_history
from beatrice_ref.upstream import load_trainer
from dareda.noise import Stream, noise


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
