"""Tests for tools/live_demo.py that need no microphone."""

import importlib.util
import subprocess
import sys
from importlib.metadata import requires
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import soundfile
from beatrice_ref.live import Readout

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "live_demo.py"

DEVICES = [
    {"name": "Headset Microphone", "max_input_channels": 2, "max_output_channels": 0},
    {"name": "Headset Earphone", "max_input_channels": 0, "max_output_channels": 2},
    {"name": "TV", "max_input_channels": 0, "max_output_channels": 8},
    {"name": "Laptop Speakers", "max_input_channels": 0, "max_output_channels": 2},
]


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    """The script, loaded as a module without running it."""
    spec = importlib.util.spec_from_file_location("live_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numbered(devices: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return dict(enumerate(devices, start=20))


def test_a_device_is_found_by_part_of_its_name_or_by_number(demo: ModuleType) -> None:
    devices = numbered(DEVICES)
    assert demo.find_device(devices, "output", "headset", default=22) == 21
    assert demo.find_device(devices, "input", "headset", default=20) == 20
    assert demo.find_device(devices, "output", "23", default=22) == 23
    assert demo.find_device(devices, "output", None, default=22) == 22


@pytest.mark.parametrize("wanted", ["nothing like this", "e", "20"])
def test_an_unclear_device_is_an_error(demo: ModuleType, wanted: str) -> None:
    # No match, several matches, and a microphone asked to play sound.
    with pytest.raises(ValueError, match="--list-devices"):
        demo.find_device(numbered(DEVICES), "output", wanted, default=22)


def test_the_expected_delay_adds_up_every_part(demo: ModuleType) -> None:
    text = demo.describe_delay(
        chunk_ms=40, processing_ms=35.0, model_samples=661, sound_card_ms=22.5
    )
    # 661 samples at 24 kHz are 27.54 ms. The total is 125.04 ms.
    for number in ("40 ms", "35 ms", "28 ms", "22 ms", "125 ms"):
        assert number in text


def test_the_live_line_and_the_summary_show_drops_and_late_chunks(
    demo: ModuleType,
) -> None:
    readout = Readout(
        behind_ms=81.0,
        level_db=-23.4,
        loudest_db=-12.0,
        chunks=1000,
        dropped=3,
        dropped_ms=145.0,
        late=4,
        silence_ms=160.0,
        average_ms=24.0,
        slowest_ms=91.0,
    )
    line = demo.live_line(readout, extra_ms=50.0)
    for part in ("behind  131 ms", "-23 dB", "dropped 3", "late 4"):
        assert part in line
    summary = demo.summary(readout, chunk_ms=40, card_problems=2)
    for part in ("3 times", "145 ms", "4 of 1000", "160 ms", "0.60", "91 ms"):
        assert part in summary
    assert "kept up" in summary
    too_slow = readout._replace(average_ms=50.0)
    assert "too slow" in demo.summary(too_slow, chunk_ms=40, card_problems=0)


def test_the_script_rejects_a_chunk_that_is_not_whole_frames() -> None:
    command = [sys.executable, SCRIPT, "--chunk-ms", "25"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "multiple of 10" in result.stderr


def test_the_sound_card_package_never_ships() -> None:
    assert not [line for line in requires("dareda") if "sounddevice" in line]


def test_every_run_saves_its_summary(demo: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "listening"  # It does not exist yet.
    first = demo.save_text(folder, "2026-12-14_10-30-00", "Summary\n  Dropped: 0")
    second = demo.save_text(folder, "2026-12-14_10-31-00", "another run")
    assert first.name == "live_2026-12-14_10-30-00.txt"
    assert first.read_text(encoding="utf-8") == "Summary\n  Dropped: 0\n"
    assert second.read_text(encoding="utf-8") == "another run\n"


def test_summaries_go_to_a_folder_that_git_ignores(demo: ModuleType) -> None:
    root = SCRIPT.parent.parent
    assert demo.LISTENING_FOLDER == root / "models" / "listening"
    path = str(demo.LISTENING_FOLDER / "live_x.txt")
    command = ["git", "check-ignore", "--quiet", path]
    assert subprocess.run(command, cwd=root).returncode == 0


def test_a_recording_keeps_every_block_in_order(
    demo: ModuleType, tmp_path: Path
) -> None:
    blocks = [np.full(160, value, dtype=np.float32) for value in (0.1, 0.2, 0.3)]
    file = demo.save_sound(tmp_path, "2026-12-14_10-30-00", "input", blocks, 16000)
    assert file.name == "live_2026-12-14_10-30-00_input.wav"
    sound, sample_rate = soundfile.read(file, dtype="float32")
    assert sample_rate == 16000
    np.testing.assert_array_equal(sound, np.concatenate(blocks))
