"""The whole streaming chain matches the trainer, from samples to samples."""

from typing import Any

import numpy as np
import pytest
import torch
from beatrice_ref.convert import convert, limited_history
from beatrice_ref.files import read_clip
from beatrice_ref.pitch import nearest_in_table
from beatrice_ref.streaming_layers import HISTORY_FRAMES, SILENT_START_FRAMES
from beatrice_ref.streaming_converter import StreamingConverter, stream_clip
from beatrice_ref.upstream import load_trainer
from matching import (
    CHUNK_SIZES,
    CLIPS_FOLDER,
    assert_matches,
    cut,
    exact_math,
    load_clips,
    our_noise,
)

FRAME = 160  # Input samples in one 10 ms frame.
HOP = 240  # Output samples in one 10 ms frame.
SHORT_HISTORY = 40  # Keeps the tests fast. The long stream uses the full 8 seconds.

# 2.5 ms for the features, 20 ms and 5 ms in the vocoder, and 1 sample held back.
DELAY = 60 + 480 + 120 + 1

# Speaker, pitch shift, and formant shift.
Settings = tuple[int, float, float]
SETTINGS = [(0, 0.0, 0.0), (0, 12.0, 2.0), (100, -12.0, -1.5), (7, 0.3, 0.5)]

pytestmark = pytest.mark.usefixtures("one_thread")


def offline_audio(
    converter: Any, audio: torch.Tensor, settings: Settings, seed: int = 0
) -> torch.Tensor:
    """Run the trainer's untouched model. Returns [batch, samples].

    Only its random numbers, its history, and the last digit of its pitch in Hz are
    ours. Silence goes before and after the audio, and is cut off the output again.
    """
    batch_size, _, samples = audio.shape
    # The streaming frames start 40 samples before the audio (decision D47).
    before = audio.new_zeros(batch_size, 1, SILENT_START_FRAMES * FRAME + 40)
    # Plenty, so that the trainer's own end of the clip stays out of the comparison.
    after = audio.new_zeros(batch_size, 1, 10 * FRAME + 120)
    audio = torch.cat([before, audio, after], dim=2)
    frames = audio.size(2) // FRAME
    speaker, pitch_shift, formant_shift = settings

    def use_pitch_table(_: Any, inputs: tuple[torch.Tensor, ...]) -> Any:
        features, pitch, voice = inputs
        return features, nearest_in_table(pitch.to(torch.float32)), voice

    hook = converter.vocoder.register_forward_pre_hook(use_pitch_table)
    backbone = converter.frozen_modules["phone_extractor"].backbone
    try:
        with (
            exact_math(audio.dtype),
            our_noise(seed, frames, batch_size, audio.dtype),
            limited_history(backbone, SHORT_HISTORY),
        ):
            output = converter(
                audio,
                target_speaker_id=torch.full((batch_size,), speaker),
                formant_shift_semitone=torch.full((batch_size,), formant_shift),
                pitch_shift_semitone=torch.full((batch_size,), pitch_shift),
            )
    finally:
        hook.remove()
    assert output.dtype == audio.dtype
    start = before.size(2) * 3 // 2
    return output[:, 0, start : start + samples * 3 // 2]


def make_layer(
    converter: Any, settings: Settings, seed: int = 0
) -> StreamingConverter:
    speaker, pitch_shift, formant_shift = settings
    return StreamingConverter(
        converter, speaker, seed, pitch_shift, formant_shift, SHORT_HISTORY
    )


def stream(layer: StreamingConverter, audio: torch.Tensor, chunks: str) -> torch.Tensor:
    """Stream whole frames of audio. Returns [batch, samples], delay included."""
    with exact_math(audio.dtype):
        state = layer.start(len(audio))
        outputs = []
        for chunk in cut(audio, [size * FRAME for size in CHUNK_SIZES[chunks]]):
            output, state = layer.step(chunk, state)
            assert output.shape == (len(audio), chunk.size(2) // FRAME * HOP)
            assert output.dtype == audio.dtype
            outputs.append(output)
    return torch.cat(outputs, dim=1)


def check(
    converter: Any, dtype: torch.dtype, chunks: str, settings: Settings
) -> None:
    """Compare every finished sample of the first 3 seconds of each clip."""
    audio = load_clips(dtype)[0][:, :, : 300 * FRAME]
    offline = offline_audio(converter, audio, settings)
    streamed = stream(make_layer(converter, settings), audio, chunks)[:, DELAY:]
    for ours, theirs in zip(streamed, offline, strict=True):
        assert_matches("whole chain", ours, theirs[: len(ours)])
        start = 10 * HOP
        assert_matches("whole chain, first 10 frames", ours[:start], theirs[:start])


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_streaming_matches_offline(
    chunks: str, dtype: torch.dtype, converters: dict[torch.dtype, Any]
) -> None:
    check(converters[dtype], dtype, chunks, settings=(0, 0.0, 0.0))


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("settings", SETTINGS[1:])
def test_streaming_matches_offline_with_other_voices_and_shifts(
    settings: Settings, dtype: torch.dtype, converters: dict[torch.dtype, Any]
) -> None:
    check(converters[dtype], dtype, "random", settings)


def short_speech(frames: int, start: int = 8000) -> torch.Tensor:
    """Return loud speech in float64, [1, 1, samples]."""
    clip = read_clip(CLIPS_FOLDER / "speech.wav")[start : start + frames * FRAME]
    return torch.from_numpy(clip).double()[None, None]


@torch.no_grad()
def test_delay_is_exact_and_nothing_waits_for_the_next_chunk(
    converters: dict[torch.dtype, Any],
) -> None:
    converter = converters[torch.float64]
    layer = make_layer(converter, SETTINGS[0])
    assert layer.delay_samples == DELAY == 661
    audio = short_speech(30)
    offline = offline_audio(converter, audio, SETTINGS[0])[0]
    streamed = stream(layer, audio, "1")[0]
    assert_matches("whole chain", streamed[DELAY:], offline[: len(streamed) - DELAY])
    for wrong in (DELAY - 1, DELAY + 1):
        error = streamed[wrong:] - offline[: len(streamed) - wrong]
        assert error.abs().max() > 1e-3

    # The last sample of chunk 12 must already change the output of chunk 12.
    changed = audio.clone()
    changed[0, 0, 13 * FRAME - 1] += 0.3
    first_change = int((stream(layer, changed, "1")[0] != streamed).nonzero()[0])
    assert 12 * HOP <= first_change < 13 * HOP


@torch.no_grad()
def test_two_streams_do_not_mix(converters: dict[torch.dtype, Any]) -> None:
    converter = converters[torch.float64]
    sounds = [short_speech(40), short_speech(40, start=30000)]
    voices = [(SETTINGS[0], 0), (SETTINGS[2], 7)]  # The settings and the noise seed.
    layers = [make_layer(converter, *voice) for voice in voices]
    outputs: list[list[torch.Tensor]] = [[], []]
    with exact_math(torch.float64):
        states = [layer.start() for layer in layers]
        for start in range(0, 40 * FRAME, 2 * FRAME):  # The two streams take turns.
            for i, (layer, sound) in enumerate(zip(layers, sounds, strict=True)):
                chunk = sound[:, :, start : start + 2 * FRAME]
                output, states[i] = layer.step(chunk, states[i])
                outputs[i].append(output)

    for output, sound, voice in zip(outputs, sounds, voices, strict=True):
        ours = torch.cat(output, dim=1)[0, DELAY:]
        theirs = offline_audio(converter, sound, *voice)[0, : len(ours)]
        assert_matches("whole chain, two streams", ours, theirs)


@torch.no_grad()
def test_no_weights_are_prepared_during_a_stream(
    converter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer = make_layer(converter, SETTINGS[0])

    def too_late(_: Any) -> None:
        raise AssertionError("weights were prepared during the stream")

    trainer = load_trainer()
    for kind in (trainer.WSConv1d, trainer.WSLinear):
        monkeypatch.setattr(kind, "standardized_weight", too_late)
    stream(layer, short_speech(10).float(), "2")


@torch.no_grad()
@pytest.mark.parametrize("chunks", ["1", "random"])
def test_weights_prepared_once_give_identical_output(
    chunks: str, converter: Any
) -> None:
    audio = short_speech(100).float()
    layer = make_layer(converter, SETTINGS[0])
    once = stream(layer, audio, chunks)

    # Put back the trainer's own layers, which prepare their weights on every step.
    swapped = 0
    vocoder = layer.vocoder
    for stack in (
        layer.join.phone.backbone,
        layer.join.pitch.backbone,
        vocoder.prenet,
        vocoder.pulse_stack,
        vocoder.noise_stack,
        vocoder.filter_stack,
    ):
        for block in stack.blocks.layers:
            block.widen, block.narrow = block.block.pwconv1, block.block.pwconv2
            swapped += isinstance(block.widen, load_trainer().WSLinear)
    assert swapped > 0
    vocoder.pulse_post = converter.vocoder.ir_generator_post
    vocoder.noise_post = converter.vocoder.aperiodicity_generator_post
    vocoder.filter_post = converter.vocoder.post_filter_generator_post
    assert torch.equal(once, stream(layer, audio, chunks))


@torch.no_grad()
def test_chunk_that_is_not_whole_frames_is_rejected(converter: Any) -> None:
    layer = make_layer(converter, SETTINGS[0])
    with pytest.raises(ValueError, match="whole frames"):
        layer.step(torch.zeros(1, 1, 100), layer.start())


@torch.no_grad()
@pytest.mark.parametrize("leftover", [0, 1, 100])
def test_a_streamed_clip_is_complete_and_lines_up_with_its_input(
    leftover: int, converter: Any
) -> None:
    audio = short_speech(60).float()[0, 0, : 59 * FRAME + leftover]
    ours = stream_clip(converter, audio.numpy(), history_frames=SHORT_HISTORY)
    assert ours.dtype == np.float32
    assert len(ours) == len(audio) * 3 // 2

    # Offline gets the same clip with silence after it, up to a whole frame.
    padded = torch.nn.functional.pad(audio, (0, -len(audio) % FRAME))
    theirs = offline_audio(converter, padded[None, None], SETTINGS[0])[0, : len(ours)]
    assert_matches("streamed clip", torch.from_numpy(ours), theirs)
    last = -DELAY  # What would still be inside without the silence at the end.
    assert theirs[last:].abs().max() > 1e-2
    assert_matches("streamed clip, end", torch.from_numpy(ours)[last:], theirs[last:])


@torch.no_grad()
def test_offline_and_streaming_agree_for_another_speaker(converter: Any) -> None:
    audio = short_speech(60).float()[0, 0].numpy()
    ours = stream_clip(converter, audio, speaker=100)
    padded = np.concatenate([np.zeros(40, np.float32), audio, np.zeros(1600, np.float32)])
    settings = {"history_frames": HISTORY_FRAMES, "silent_start": True}
    theirs = convert(converter, padded, 0, speaker=100, **settings)[60:][: len(ours)]
    assert_matches("streamed clip", torch.from_numpy(ours), torch.from_numpy(theirs))


@torch.no_grad()
def test_the_flush_silence_is_enough_and_one_frame_less_is_not(converter: Any) -> None:
    layer = make_layer(converter, SETTINGS[0])
    assert layer.flush_samples == 480
    finished = 10 * HOP - layer.delay_samples  # After 10 frames of audio.
    assert finished + layer.flush_samples * 3 // 2 >= 10 * HOP
    assert finished + (layer.flush_samples - FRAME) * 3 // 2 < 10 * HOP


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize("pitch_shift", [12.0, -12.0])
def test_a_long_stream_matches_as_well_at_the_end_as_at_the_start(
    pitch_shift: float, converter: Any
) -> None:
    """Stream over 60 seconds of speech, alone and in mixed chunks."""
    names = ["speech", "low_speech", "speech_pause_speech"]
    clips = [read_clip(CLIPS_FOLDER / f"{name}.wav") for name in names]
    once = np.concatenate([clip[: len(clip) // FRAME * FRAME] for clip in clips])
    audio = np.tile(once, 3)
    assert len(audio) >= 60 * 16000
    # The streaming frames start 40 samples before the audio (decision D47).
    before, after = np.zeros(40, np.float32), np.zeros(10 * FRAME, np.float32)
    offline = convert(
        converter,
        np.concatenate([before, audio, after]),
        seed=0,
        history_frames=HISTORY_FRAMES,
        pitch_shift=pitch_shift,
        silent_start=True,
    )[60:]

    layer = StreamingConverter(converter, pitch_shift=pitch_shift)
    state = layer.start()
    outputs = []
    for chunk in cut(torch.from_numpy(audio)[None, None], [7 * FRAME, FRAME, 3200]):
        output, state = layer.step(chunk, state)
        outputs.append(output)

    ours = torch.cat(outputs, dim=1)[0, DELAY:]
    theirs = torch.from_numpy(offline)[: len(ours)]
    assert_matches("whole chain, 69 s", ours, theirs)
    # The same speech comes back every third, so each third is as hard as the others.
    # An error that grows with time would make the last one much worse.
    third = len(once) // FRAME * HOP
    first, _, last = [
        (ours - theirs)[i * third : (i + 1) * third].abs().max().item()
        for i in range(3)
    ]
    print(f"largest error: first third {first:.1e}, last third {last:.1e}")
    assert last < 3 * first
