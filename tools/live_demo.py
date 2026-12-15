"""Hear your own voice converted, live. For listening only. It never ships.

Wear headphones. Through speakers, the converted voice goes back into the microphone.

Examples:
    uv run python tools/live_demo.py --list-devices
    uv run python tools/live_demo.py --headphones headset

Each run saves its summary in models/listening/, which Git ignores. With --record it
also saves what you said, what you heard, and the same speech converted offline.
"""

import argparse
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice
import soundfile
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))

from beatrice_ref.convert import convert
from beatrice_ref.load_model import PRETRAINED_FOLDER, load_converter
from beatrice_ref.files import INPUT_SAMPLE_RATE, OUTPUT_SAMPLE_RATE
from beatrice_ref.live import LiveLoop, Readout
from beatrice_ref.streaming_layers import HISTORY_FRAMES
from beatrice_ref.streaming_converter import StreamingConverter

LISTENING_FOLDER = ROOT / "models" / "listening"

REMINDER = """
==================================================================
  WEAR HEADPHONES. Through speakers, the converted voice goes back
  into the microphone and is converted again, louder and louder.
==================================================================
"""

# Time kept free on top of the slowest usual chunk: 10 ms because the microphone
# delivers its sound in blocks of 10 ms, and 10 ms for small hiccups.
SAFETY_MS = 20

# Below this level, the model mostly makes rumble (decision D42).
QUIET_DB = -40


def find_device(
    devices: dict[int, dict[str, Any]], kind: str, wanted: str | None, default: int
) -> int:
    """Return the number of the sound device to use.

    devices: the choices, by number.
    kind: "input" or "output".
    wanted: a device number, or a part of its name. `None` means the default.
    """
    if wanted is None:
        return default
    usable = {
        number: device["name"]
        for number, device in devices.items()
        if device[f"max_{kind}_channels"] > 0
    }
    if wanted.isdigit():
        found = [number for number in usable if number == int(wanted)]
    else:
        found = [n for n, name in usable.items() if wanted.lower() in name.lower()]
    if len(found) != 1:
        raise ValueError(
            f"{len(found)} {kind} devices match {wanted!r}. "
            "See them with --list-devices, then give a number or a longer name."
        )
    return found[0]


def describe_delay(
    chunk_ms: int, processing_ms: float, model_samples: int, sound_card_ms: float
) -> str:
    """Return a small table of where the delay comes from."""
    model_ms = 1000 * model_samples / OUTPUT_SAMPLE_RATE
    total = chunk_ms + processing_ms + model_ms + sound_card_ms
    return (
        "Expected delay, from your mouth to your ears:\n"
        f"  fill one chunk          {chunk_ms:4.0f} ms\n"
        f"  convert it, plus safety {processing_ms:4.0f} ms\n"
        f"  inside the model        {model_ms:4.0f} ms\n"
        f"  sound card buffers      {sound_card_ms:4.0f} ms (as the card reports)\n"
        f"  total                   {total:4.0f} ms"
    )


def live_line(readout: Readout, extra_ms: float) -> str:
    """Return the line that updates while the demo runs.

    extra_ms: the delay outside the loop, from the model and the sound card.
    """
    bars = round(min(max((readout.level_db + 60) / 60, 0), 1) * 20)
    return (
        f"behind {readout.behind_ms + extra_ms:4.0f} ms | "
        f"level {readout.level_db:4.0f} dB [{'#' * bars:<20}] | "
        f"dropped {readout.dropped} | late {readout.late}"
    )


def summary(readout: Readout, chunk_ms: int, card_problems: int) -> str:
    """Return the report that is printed at the end."""
    share = readout.average_ms / chunk_ms
    verdict = "it kept up" if share < 1 else "it is too slow for this chunk size"
    lines = [
        "Summary",
        f"  Speed:   {readout.average_ms:.0f} ms for each {chunk_ms} ms chunk on "
        f"average (RTF {share:.2f}), so {verdict}. Slowest: {readout.slowest_ms:.0f} ms",
        f"  Dropped: {readout.dropped} times, {readout.dropped_ms:.0f} ms of input",
        f"  Late:    {readout.late} of {readout.chunks} chunks, "
        f"{readout.silence_ms:.0f} ms of silence",
        f"  Loudest: {readout.loudest_db:.0f} dB",
    ]
    if readout.loudest_db < QUIET_DB:
        lines.append("           That is very quiet. Turn the microphone up.")
    lines.append(f"  Sound card: it lost sound {card_problems} times")
    return "\n".join(lines)


def save_text(folder: Path, run_name: str, text: str) -> Path:
    """Save the report of one run, and return its file."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"live_{run_name}.txt"
    file.write_text(text + "\n", encoding="utf-8")
    return file


def save_sound(
    folder: Path, run_name: str, what: str, blocks: list[np.ndarray], sample_rate: int
) -> Path:
    """Save the blocks of one sound in order, and return its file."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"live_{run_name}_{what}.wav"
    soundfile.write(file, np.concatenate(blocks), sample_rate, subtype="FLOAT")
    return file


def measure_processing_ms(converter: StreamingConverter, chunk_ms: int) -> float:
    """Return how much time to allow for converting one chunk, in ms."""
    random = np.random.default_rng(0)
    chunk = 0.05 * random.standard_normal((1, 1, chunk_ms * 16), dtype=np.float32)
    state = converter.start()
    times = []
    for _ in range(2000 // chunk_ms):
        start = time.perf_counter()
        _, state = converter.step(torch.from_numpy(chunk), state)
        times.append(1000 * (time.perf_counter() - start))
    # Leave out the slowest few. They are often other programs getting in the way.
    return float(np.percentile(times, 95)) + SAFETY_MS


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hear your voice converted, live.")
    parser.add_argument("--list-devices", action="store_true", help="and then stop")
    parser.add_argument("--microphone", help="a device number, or part of its name")
    parser.add_argument("--headphones", help="a device number, or part of its name")
    parser.add_argument("--chunk-ms", type=int, default=40, help="a multiple of 10")
    parser.add_argument("--speaker", type=int, default=0, help="the target voice")
    parser.add_argument("--pitch-shift", type=float, default=0.0, help="in semitones")
    parser.add_argument("--formant-shift", type=float, default=0.0, help="-2 to +2")
    parser.add_argument("--seconds", type=float, help="stop by itself after this time")
    parser.add_argument(
        "--record",
        action="store_true",
        help="also save your voice, the live output, and an offline conversion",
    )
    arguments = parser.parse_args()
    if arguments.chunk_ms <= 0 or arguments.chunk_ms % 10 != 0:
        parser.error("--chunk-ms must be a multiple of 10")
    return arguments


def preferred_sound_system() -> dict[str, Any]:
    """Return WASAPI on Windows, because it has the smallest delay there."""
    systems = sounddevice.query_hostapis()
    for system in systems:
        if system["name"] == "Windows WASAPI":
            return system
    return systems[sounddevice.default.hostapi]


def main() -> None:
    arguments = parse_arguments()
    system = preferred_sound_system()
    devices = {n: sounddevice.query_devices(n) for n in system["devices"]}
    if arguments.list_devices:
        for number, device in devices.items():
            kind = "microphone" if device["max_input_channels"] else "headphones"
            print(f"{number:3}  {kind:<10}  {device['name']}")
        return
    try:
        microphone = find_device(
            devices, "input", arguments.microphone, system["default_input_device"]
        )
        headphones = find_device(
            devices, "output", arguments.headphones, system["default_output_device"]
        )
    except ValueError as error:
        sys.exit(str(error))

    print(REMINDER)
    print(f"Microphone: {devices[microphone]['name']}")
    print(f"Headphones: {devices[headphones]['name']}")
    print("Loading the model, and measuring its speed ...", flush=True)
    torch.set_num_threads(1)  # More threads are no faster for chunks this small.
    model = load_converter(PRETRAINED_FOLDER)
    with torch.inference_mode():
        converter = StreamingConverter(
            model,
            arguments.speaker,
            pitch_shift=arguments.pitch_shift,
            formant_shift=arguments.formant_shift,
        )
        heard, played, report = run(
            converter, arguments, microphone, headphones, system["name"]
        )
    print("\n\n" + report)

    run_name = time.strftime("%Y-%m-%d_%H-%M-%S")
    details = (
        f"Microphone: {devices[microphone]['name']}\n"
        f"Headphones: {devices[headphones]['name']}\n"
        f"Settings: {vars(arguments)}\n"
    )
    print("\nSaved", save_text(LISTENING_FOLDER, run_name, f"{details}\n{report}"))
    if arguments.record:
        save_recording(model, arguments, run_name, heard, played)


def save_recording(
    model: Any,
    arguments: argparse.Namespace,
    run_name: str,
    heard: list[np.ndarray],
    played: list[np.ndarray],
) -> None:
    """Save the sound of one run, and the same speech converted offline."""
    if sum(map(len, heard)) < INPUT_SAMPLE_RATE // 10:
        print("Nothing to save: the microphone gave no sound.")
        return
    print("Converting the recording offline, to compare ...", flush=True)
    offline = convert(
        model,
        np.concatenate(heard),
        seed=0,
        history_frames=HISTORY_FRAMES,
        pitch_shift=arguments.pitch_shift,
        formant_shift=arguments.formant_shift,
        silent_start=True,
        speaker=arguments.speaker,
    )
    for what, blocks, sample_rate in (
        ("input", heard, INPUT_SAMPLE_RATE),
        ("output", played, OUTPUT_SAMPLE_RATE),
        ("offline", [offline], OUTPUT_SAMPLE_RATE),
    ):
        print(
            "Saved", save_sound(LISTENING_FOLDER, run_name, what, blocks, sample_rate)
        )


def run(
    converter: StreamingConverter,
    arguments: argparse.Namespace,
    microphone: int,
    headphones: int,
    system_name: str,
) -> tuple[list[np.ndarray], list[np.ndarray], str]:
    """Connect the loop to the sound card until the user stops it.

    Returns what the microphone gave, what the headphones played, and the report.
    The two sounds are empty without --record.
    """
    chunk_ms = arguments.chunk_ms
    processing_ms = measure_processing_ms(converter, chunk_ms)
    loop = LiveLoop(converter, chunk_ms, processing_ms)
    card_problems = 0
    heard: list[np.ndarray] = []
    played: list[np.ndarray] = []

    def hear(samples: np.ndarray, _frames: int, _time: Any, status: Any) -> None:
        nonlocal card_problems
        card_problems += bool(status.input_overflow)
        block = samples[:, 0].copy()
        loop.hear(block)
        if arguments.record:
            heard.append(block)

    def play(samples: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        nonlocal card_problems
        card_problems += bool(status.output_underflow)
        block = loop.play(frames)
        samples[:, 0] = block
        if arguments.record:
            played.append(block)

    options: dict[str, Any] = {"channels": 1, "dtype": "float32", "latency": "low"}
    if system_name == "Windows WASAPI":
        # Windows then changes the sample rate for us.
        options["extra_settings"] = sounddevice.WasapiSettings(auto_convert=True)
    speaker_stream = sounddevice.OutputStream(
        device=headphones,
        samplerate=OUTPUT_SAMPLE_RATE,
        blocksize=OUTPUT_SAMPLE_RATE // 100,
        callback=play,
        **options,
    )
    microphone_stream = sounddevice.InputStream(
        device=microphone,
        samplerate=INPUT_SAMPLE_RATE,
        blocksize=INPUT_SAMPLE_RATE // 100,
        callback=hear,
        **options,
    )
    sound_card_ms = 1000 * (speaker_stream.latency + microphone_stream.latency)
    model_ms = 1000 * converter.delay_samples / OUTPUT_SAMPLE_RATE
    delay = describe_delay(
        chunk_ms, processing_ms, converter.delay_samples, sound_card_ms
    )
    print("\n" + delay)
    if arguments.seconds is None:
        input("\nHeadphones on? Press Enter to start, and Ctrl+C to stop. ")

    # A normal Ctrl+C could stop the program in the middle of a chunk.
    stop = False

    def ask_to_stop(*_: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, ask_to_stop)
    start = last_print = time.perf_counter()
    with speaker_stream:
        with microphone_stream:
            while not stop:
                if not loop.convert_next():
                    time.sleep(0.001)
                now = time.perf_counter()
                if now - last_print > 0.2:
                    last_print = now
                    line = live_line(loop.readout(), model_ms + sound_card_ms)
                    print(f"\r{line}", end="  ", flush=True)
                if arguments.seconds and now - start > arguments.seconds:
                    stop = True
        loop.finish()
        while loop.readout().behind_ms > 0:
            time.sleep(0.01)
        # The last sound still has to leave the sound card.
        time.sleep(speaker_stream.latency)
    report = summary(loop.readout(), chunk_ms, card_problems)
    return heard, played, f"{report}\n\n{delay}"


if __name__ == "__main__":
    main()
