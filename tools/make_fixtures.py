"""Make the test clips and their golden outputs in tests/fixtures/.

Run it again after a deliberate change: uv run python tools/make_fixtures.py
The speech clips are downloaded files, so they are copied and never generated.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))

from beatrice_ref.convert import convert
from beatrice_ref.load_model import PRETRAINED_FOLDER, load_converter
from beatrice_ref.files import INPUT_SAMPLE_RATE, read_clip, write_record

FIXTURES = ROOT / "tests" / "fixtures"
SEED = 0
DOWNLOADED = ["speech", "low_speech"]

# Where the speaker pauses between two phrases, in samples: 2.4 s.
PAUSE_IN_SPEECH = int(2.4 * INPUT_SAMPLE_RATE)

# Three octaves of a major scale, in semitones above the lowest note.
LOWEST_NOTE = 110.0
SCALE = [12 * octave + step for octave in range(3) for step in (0, 2, 4, 5, 7, 9, 11)]
SCALE.append(36)

# Rough resonances of an "ah" vowel: center in Hz, width in Hz, strength.
VOWEL = [(700, 130, 1.0), (1220, 140, 0.5), (2600, 200, 0.2)]


def sing(pitch: np.ndarray) -> np.ndarray:
    """Return an "ah" sound that follows `pitch`, given in Hz for every sample."""
    phase = 2 * np.pi * np.cumsum(pitch) / INPUT_SAMPLE_RATE
    sound = np.zeros(len(pitch))
    for harmonic in range(1, 73):
        frequency = harmonic * pitch
        loudness = sum(
            strength / (1 + ((frequency - center) / width) ** 2)
            for center, width, strength in VOWEL
        ) / np.sqrt(harmonic)
        # Leave out anything near 8 kHz, the highest pitch a 16 kHz file can hold.
        loudness = np.where(frequency < 7600, loudness, 0)
        sound += loudness * np.sin(harmonic * phase)

    fade = np.linspace(0, 1, 320)  # 20 ms, so notes start and stop without clicks.
    sound[: len(fade)] *= fade
    sound[-len(fade) :] *= fade[::-1]
    return 0.35 * sound / np.abs(sound).max()


def sung_scale() -> np.ndarray:
    """110 Hz to 880 Hz in 0.3 s notes, then 1.5 s of 440 Hz with vibrato."""
    note_length = int(0.3 * INPUT_SAMPLE_RATE)
    notes = [
        sing(np.full(note_length, LOWEST_NOTE * 2 ** (step / 12))) for step in SCALE
    ]
    time = np.arange(int(1.5 * INPUT_SAMPLE_RATE)) / INPUT_SAMPLE_RATE
    # Half a semitone up and down, 5.5 times a second.
    wobble = 0.5 * np.sin(2 * np.pi * 5.5 * time)
    notes.append(sing(440 * 2 ** (wobble / 12)))
    return np.concatenate(notes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the files in tests/fixtures/.")
    parser.add_argument("--output", type=Path, default=FIXTURES, help="another folder")
    output = parser.parse_args().output
    clips, golden = output / "clips", output / "golden"
    clips.mkdir(parents=True, exist_ok=True)
    golden.mkdir(exist_ok=True)

    for name in DOWNLOADED:
        clip = clips / f"{name}.wav"
        if not clip.exists():
            shutil.copyfile(FIXTURES / "clips" / f"{name}.wav", clip)
    speech = read_clip(clips / "speech.wav")
    silence = np.zeros(INPUT_SAMPLE_RATE, dtype=np.float32)
    generated = {
        "sung_scale": sung_scale(),
        "silence_then_voice": np.concatenate([silence, speech]),
        # What a conversation looks like: talk, 2 s of silence, more talk.
        "speech_pause_speech": np.concatenate(
            [speech[:PAUSE_IN_SPEECH], silence, silence, speech[PAUSE_IN_SPEECH:]]
        ),
    }
    for name, audio in generated.items():
        soundfile.write(
            clips / f"{name}.wav", audio, INPUT_SAMPLE_RATE, subtype="PCM_16"
        )

    converter = load_converter(PRETRAINED_FOLDER)
    for name in (*DOWNLOADED, *generated):
        clip = clips / f"{name}.wav"
        output_file = golden / f"{name}.npy"
        np.save(output_file, convert(converter, read_clip(clip), SEED))
        write_record(output_file, clip, SEED)


if __name__ == "__main__":
    main()
