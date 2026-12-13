"""Convert one WAV file with the golden reference.

Example: uv run python tools/convert.py input.wav output.wav
"""

import argparse
import sys
from pathlib import Path

import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from beatrice_ref.convert import convert
from beatrice_ref.converter import PRETRAINED_FOLDER, load_converter
from beatrice_ref.files import OUTPUT_SAMPLE_RATE, read_clip, write_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert one 16 kHz mono WAV file.")
    parser.add_argument("input", type=Path, help="a 16 kHz mono WAV file")
    parser.add_argument("output", type=Path, help="the 24 kHz WAV file to write")
    parser.add_argument("--seed", type=int, default=0, help="picks the noise")
    arguments = parser.parse_args()

    try:
        audio = read_clip(arguments.input)
    except ValueError as error:
        parser.error(str(error))

    converted = convert(load_converter(PRETRAINED_FOLDER), audio, arguments.seed)
    soundfile.write(arguments.output, converted, OUTPUT_SAMPLE_RATE, subtype="FLOAT")
    write_record(arguments.output, arguments.input, arguments.seed)


if __name__ == "__main__":
    main()
