"""Read input clips, and record how each converted output was made."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import soundfile
import torch

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000


def read_clip(file: Path) -> np.ndarray:
    """Return the samples of a 16 kHz mono file as float32, shape [samples]."""
    audio, sample_rate = soundfile.read(file, dtype="float32", always_2d=True)
    channels = audio.shape[1]
    if sample_rate != INPUT_SAMPLE_RATE or channels != 1:
        raise ValueError(
            f"{file} must be {INPUT_SAMPLE_RATE} Hz mono, "
            f"but it is {sample_rate} Hz with {channels} channel(s)"
        )
    return audio[:, 0]


def write_record(
    output_file: Path, input_file: Path, seed: int, streaming: bool = False
) -> None:
    """Write a JSON file next to the output, saying how the output was made.

    Another CPU or PyTorch version can round differently. When two outputs differ,
    their records show whether that could be why.
    """
    record = {
        "input": input_file.name,
        "input_sha256": hashlib.sha256(input_file.read_bytes()).hexdigest(),
        "seed": seed,
        "speaker": 0,
        "torch": torch.__version__,
        "cpu": _cpu_model(),
        "cpu_instructions": torch.backends.cpu.get_cpu_capability(),
    }
    if streaming:
        record["streaming"] = True
    text = json.dumps(record, indent=2) + "\n"
    output_file.with_suffix(".json").write_text(text, encoding="utf-8", newline="\n")


def _cpu_model() -> str:
    """Return the CPU's product name, or the best description Python has."""
    if platform.system() == "Windows":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
            return winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()
