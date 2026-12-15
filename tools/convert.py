"""Convert one WAV file with the golden reference, or with the streaming reference.

Example: uv run python tools/convert.py input.wav output.wav
"""

import argparse
import sys
from pathlib import Path

import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from beatrice_ref.convert import convert
from beatrice_ref.load_model import PRETRAINED_FOLDER, load_converter
from beatrice_ref.files import OUTPUT_SAMPLE_RATE, read_clip, write_record
from beatrice_ref.streaming_converter import stream_clip


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert one 16 kHz mono WAV file.")
    parser.add_argument("input", type=Path, help="a 16 kHz mono WAV file")
    parser.add_argument("output", type=Path, help="the 24 kHz WAV file to write")
    parser.add_argument("--seed", type=int, default=0, help="picks the noise")
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="convert in 10 ms chunks, as in a live stream",
    )
    arguments = parser.parse_args()

    try:
        audio = read_clip(arguments.input)
    except ValueError as error:
        parser.error(str(error))

    convert_clip = stream_clip if arguments.streaming else convert
    converter = load_converter(PRETRAINED_FOLDER)
    converted = convert_clip(converter, audio, seed=arguments.seed)
    soundfile.write(arguments.output, converted, OUTPUT_SAMPLE_RATE, subtype="FLOAT")
    write_record(
        arguments.output, arguments.input, arguments.seed, arguments.streaming
    )
    seconds = len(converted) / OUTPUT_SAMPLE_RATE
    print(f"Wrote {arguments.output.as_posix()}: {seconds:.1f} seconds of sound.")


if __name__ == "__main__":
    main()
