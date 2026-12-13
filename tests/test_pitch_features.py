"""Our copy of the pitch feature code gives the same numbers as the trainer's."""

import numpy as np
import pytest
import torch
from beatrice_ref.files import read_clip
from beatrice_ref.pitch import extract_pitch_features
from beatrice_ref.upstream import load_trainer
from matching import CLIPS_FOLDER


def our_features(audio: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Run our copy on whole clips, [batch, samples], the way the trainer does."""
    padded = torch.nn.functional.pad(audio, (200, 200))
    nothing_before = torch.zeros(len(audio), 64, 1, dtype=audio.dtype.to_complex())
    return extract_pitch_features(padded, nothing_before)[:3]


def tone(loudness: float) -> torch.Tensor:
    times = torch.arange(16000) / 16000
    return loudness * torch.sin(2 * np.pi * 100 * times)[None]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("clip", ["speech", "sung_scale", "silence_then_voice"])
def test_features_equal_the_trainers_frame_for_frame(
    clip: str, dtype: torch.dtype
) -> None:
    audio = torch.from_numpy(read_clip(CLIPS_FOLDER / f"{clip}.wav")).to(dtype)[None]
    audio = audio[:, : audio.size(1) // 160 * 160]
    theirs = load_trainer().extract_pitch_features(audio)
    ours = our_features(audio)
    for our_part, their_part in zip(ours, theirs, strict=True):
        assert our_part.dtype == their_part.dtype == dtype
        assert torch.equal(our_part, their_part)


@pytest.mark.parametrize("loudness", [0.0, 1e-4, 1.0, 2.0, 4.0])
def test_features_equal_the_trainers_at_any_loudness_it_survives(
    loudness: float,
) -> None:
    theirs = load_trainer().extract_pitch_features(tone(loudness))
    for our_part, their_part in zip(our_features(tone(loudness)), theirs, strict=True):
        assert torch.equal(our_part, their_part)


@pytest.mark.parametrize("loudness", [8.0, 1000.0])
def test_very_loud_audio_does_not_crash(loudness: float) -> None:
    with pytest.raises(AssertionError):
        load_trainer().extract_pitch_features(tone(loudness))
    for part in our_features(tone(loudness)):
        assert torch.isfinite(part).all()
