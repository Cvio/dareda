"""Tests for tools/convert.py, run the way a person would run it."""

import ctypes
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
import torch
from beatrice_ref.convert import convert
from beatrice_ref.streaming_converter import stream_clip

ROOT = Path(__file__).resolve().parents[2]
SPEECH = ROOT / "tests" / "fixtures" / "clips" / "speech.wav"


def run_script(*arguments: object) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, ROOT / "tools" / "convert.py", *map(str, arguments)]
    return subprocess.run(command, capture_output=True, text=True)


@contextmanager
def new_programs_start_on(core: int) -> Iterator[None]:
    """Make programs started inside this block run on one CPU core.

    They inherit the limit from this process, which gets its own cores back after.
    """
    if sys.platform != "win32":
        pytest.skip("this helper only knows how to choose a core on Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    this_process = ctypes.c_void_p(kernel.GetCurrentProcess())
    before, available = ctypes.c_size_t(), ctypes.c_size_t()
    assert kernel.GetProcessAffinityMask(
        this_process, ctypes.byref(before), ctypes.byref(available)
    )
    assert kernel.SetProcessAffinityMask(this_process, ctypes.c_size_t(1 << core))
    try:
        yield
    finally:
        assert kernel.SetProcessAffinityMask(this_process, before)


# Many laptops have fast cores first and efficient cores last. PyTorch's math can
# round differently on each kind.
@pytest.mark.slow
@pytest.mark.parametrize("core", [0, os.cpu_count() - 1])
def test_script_output_is_identical_on_the_first_and_last_cpu_core(
    converter: Any, tmp_path: Path, core: int
) -> None:
    output_file = tmp_path / "converted.wav"
    with new_programs_start_on(core):
        result = run_script(SPEECH, output_file, "--seed", 5)
    assert result.returncode == 0, result.stderr

    speech, _ = soundfile.read(SPEECH, dtype="float32")
    written, sample_rate = soundfile.read(output_file, dtype="float32")
    assert sample_rate == 24000
    np.testing.assert_array_equal(written, convert(converter, speech, seed=5))

    record = json.loads((tmp_path / "converted.json").read_text())
    assert record["seed"] == 5
    assert record["torch"] == torch.__version__
    assert record["cpu"]


@pytest.mark.slow
def test_script_can_stream_and_loses_nothing_at_the_end(
    converter: Any, tmp_path: Path
) -> None:
    speech = soundfile.read(SPEECH, dtype="float32")[0][8000:16100]
    input_file, output_file = tmp_path / "input.wav", tmp_path / "converted.wav"
    soundfile.write(input_file, speech, 16000, subtype="FLOAT")
    result = run_script(input_file, output_file, "--seed", 5, "--streaming")
    assert result.returncode == 0, result.stderr

    written, sample_rate = soundfile.read(output_file, dtype="float32")
    assert sample_rate == 24000
    assert len(written) == len(speech) * 3 // 2
    np.testing.assert_array_equal(written, stream_clip(converter, speech, seed=5))
    assert json.loads((tmp_path / "converted.json").read_text())["streaming"] is True
    # A newcomer sees that it worked, and where the file went.
    assert result.stdout == f"Wrote {output_file.as_posix()}: 0.5 seconds of sound.\n"


@pytest.mark.parametrize(("sample_rate", "channels"), [(48000, 1), (16000, 2)])
def test_script_rejects_audio_that_is_not_16_khz_mono(
    tmp_path: Path, sample_rate: int, channels: int
) -> None:
    input_file = tmp_path / "input.wav"
    soundfile.write(input_file, np.zeros((sample_rate, channels)), sample_rate)

    result = run_script(input_file, tmp_path / "output.wav")

    assert result.returncode != 0
    assert "must be 16000 Hz mono" in result.stderr
    assert not (tmp_path / "output.wav").exists()
