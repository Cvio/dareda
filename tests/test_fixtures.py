"""Tests for the test clips and the golden outputs saved in tests/fixtures/."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
import torch

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
CLIPS = [
    "speech",
    "low_speech",
    "sung_scale",
    "silence_then_voice",
    "speech_pause_speech",
]

# Three octaves of A major, in Hz, from a standard table of note frequencies.
SCALE = [
    *(110.00, 123.47, 138.59, 146.83, 164.81, 185.00, 207.65),
    *(220.00, 246.94, 277.18, 293.66, 329.63, 369.99, 415.30),
    *(440.00, 493.88, 554.37, 587.33, 659.26, 739.99, 830.61),
    880.00,
]


def read(file: Path) -> np.ndarray:
    audio, _ = soundfile.read(file, dtype="float32")
    return audio


def heard_pitch(converter: Any, clip: str) -> np.ndarray:
    """Return the pitch the model hears in each 10 ms frame, in Hz."""
    audio = torch.from_numpy(read(FIXTURES / "clips" / f"{clip}.wav"))
    pitch_estimator = converter.frozen_modules["pitch_estimator"]
    with torch.inference_mode():
        scores, _ = pitch_estimator(audio[None, None])
        bins = pitch_estimator.sample_pitch(scores)
    return 55 * 2 ** (bins[0].numpy() / 96)


# The SHA-256 that Hugging Face lists for each file.
PUBLISHED_CLIPS = {
    # common_voice_ja_38833628_16k.wav
    "speech": "69585aab1f79a930b59405faf9fbfb6ef8d8b4fda594073d119c656fe87771cd",
    # common_voice_ja_38898180_16k.wav
    "low_speech": "e81abb8a6498d082c2124ecb88cb5a8d28f713fd870f8bd5b7414b2b69b49e74",
}


@pytest.mark.parametrize("clip", PUBLISHED_CLIPS)
def test_speech_clips_are_the_published_files(clip: str) -> None:
    actual = hashlib.sha256((FIXTURES / "clips" / f"{clip}.wav").read_bytes())
    assert actual.hexdigest() == PUBLISHED_CLIPS[clip]


def test_model_hears_every_note_of_the_sung_scale(converter: Any) -> None:
    pitch = heard_pitch(converter, "sung_scale")
    for i, note in enumerate(SCALE):
        # Each note lasts 30 frames. Skip its edges, where the pitch jumps.
        heard = pitch[i * 30 + 8 : i * 30 + 25]
        cents_off = 1200 * np.log2(heard / note)  # 100 cents are one semitone.
        assert np.abs(cents_off).max() < 20, f"note {note} Hz"


def test_model_hears_the_vibrato(converter: Any) -> None:
    # After the scale: 440 Hz, moving half a semitone each way, 5.5 times a second.
    cents = 1200 * np.log2(heard_pitch(converter, "sung_scale")[670:800] / 440)
    assert cents.max() == pytest.approx(50, abs=15)
    assert cents.min() == pytest.approx(-50, abs=15)
    upward_crossings = np.sum((cents[:-1] < 0) & (cents[1:] >= 0))
    assert upward_crossings == pytest.approx(1.3 * 5.5, abs=1)


def test_silence_clip_is_one_silent_second_then_the_speech() -> None:
    audio = read(FIXTURES / "clips" / "silence_then_voice.wav")
    assert not audio[:16000].any()
    np.testing.assert_array_equal(audio[16000:], read(FIXTURES / "clips" / "speech.wav"))


@pytest.mark.slow
def test_fixtures_regenerate_the_same_way(converter: Any, tmp_path: Path) -> None:
    script = ROOT / "tools" / "make_fixtures.py"
    subprocess.run([sys.executable, script, "--output", tmp_path], check=True)

    for clip in CLIPS:
        saved = read(FIXTURES / "clips" / f"{clip}.wav")
        remade = read(tmp_path / "clips" / f"{clip}.wav")
        # Another CPU may round a generated sample one 16-bit step differently.
        assert np.abs(saved - remade).max() <= 2**-15

        saved = np.load(FIXTURES / "golden" / f"{clip}.npy")
        remade = np.load(tmp_path / "golden" / f"{clip}.npy")
        made_on = (FIXTURES / "golden" / f"{clip}.json").read_text()
        # The float32 tolerance in CLAUDE.md, because another CPU rounds differently.
        assert np.abs(saved - remade).max() <= 1e-4 * np.abs(saved).max(), made_on


@pytest.mark.parametrize("clip", CLIPS)
def test_golden_output_says_how_it_was_made(clip: str) -> None:
    source = FIXTURES / "clips" / f"{clip}.wav"
    record = json.loads((FIXTURES / "golden" / f"{clip}.json").read_text())
    assert record["input"] == f"{clip}.wav"
    assert record["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert record["seed"] == 0
    assert record["speaker"] == 0
    assert record["torch"].startswith("2.")
    assert record["cpu"]


def test_speech_pause_speech_is_the_speech_clip_with_2_silent_seconds_inside() -> None:
    audio = read(FIXTURES / "clips" / "speech_pause_speech.wav")
    speech = read(FIXTURES / "clips" / "speech.wav")
    cut = int(2.4 * 16000)  # The speaker pauses here, between two phrases.
    pause = 2 * 16000
    np.testing.assert_array_equal(audio[:cut], speech[:cut])
    assert not audio[cut : cut + pause].any()
    np.testing.assert_array_equal(audio[cut + pause :], speech[cut:])
