"""The streaming vocoder matches the trainer's own vocoder."""

from typing import Any

import pytest
import torch
from beatrice_ref.convert import limited_history
from beatrice_ref.pitch import nearest_in_table
from beatrice_ref.streaming_vocoder import StreamingVocoder
from dareda.noise import Stream, noise
from matching import (
    CHUNK_SIZES,
    CLIPS,
    assert_matches,
    cut,
    exact_math,
    load_clips,
    our_noise,
)

HOP = 240  # Output samples in one 10 ms frame.
FEATURES_LATE = 1  # The joined features arrive this many frames late (step 6).

pytestmark = pytest.mark.usefixtures("one_thread")

# What the vocoder gets: features [batch, channels, frames], pitch [batch, frames].
Inputs = tuple[torch.Tensor, torch.Tensor]


def offline_vocoder(
    converter: Any, inputs: Inputs, speaker: int, seed: int = 0
) -> torch.Tensor:
    """Run the trainer's untouched vocoder with our noise. Returns [batch, samples]."""
    features, pitch = inputs
    batch_size, _, frames = features.shape
    weights = converter.key_value_speaker_embedding.weight[speaker]
    voice = weights.view(1, 384, 128).expand(batch_size, -1, -1)
    dtype = features.dtype
    with exact_math(dtype), our_noise(seed, frames, batch_size, dtype):
        # The trainer changes its inputs, so it gets copies.
        output, _ = converter.vocoder(features.clone(), pitch.clone(), voice)
    assert output.dtype == features.dtype
    return output[:, 0]


def stream(
    layer: StreamingVocoder, inputs: Inputs, chunks: str
) -> tuple[torch.Tensor, int]:
    """Stream the frames as `StreamingJoin` delivers them.

    Returns the output, and how many samples late it is.
    """
    features, pitch = inputs
    batch_size, channels, frames = features.shape
    # The features are 1 frame late. The pitch is 2 frames later than that. The
    # warm-up is full of nonsense, because the layer must not listen to it.
    nonsense = features.new_full((batch_size, channels, FEATURES_LATE), 9.0)
    features = torch.cat([nonsense, features], dim=2)[:, :, :frames]
    pitch_late = FEATURES_LATE + layer.lookahead
    nonsense = pitch.new_full((batch_size, pitch_late), 999.0)
    pitch = torch.cat([nonsense, pitch], dim=1)[:, :frames]

    state = layer.initial_state(batch_size, warm_up=FEATURES_LATE)
    outputs = []
    feature_chunks = cut(features, CHUNK_SIZES[chunks])
    pitch_chunks = cut(pitch[:, None], CHUNK_SIZES[chunks])
    for chunk, pitch_chunk in zip(feature_chunks, pitch_chunks, strict=True):
        output, state = layer.step(chunk, pitch_chunk[:, 0], state)
        assert output.shape == (batch_size, chunk.size(2) * HOP)
        outputs.append(output)
    return torch.cat(outputs, dim=1), FEATURES_LATE * HOP + layer.delay_samples


@pytest.fixture(scope="module")
def real_inputs(converter: Any) -> Inputs:
    """What the real vocoder gets for the first 3 seconds of every clip."""
    audio = load_clips(torch.float32)[0][:, :, : 300 * 160]
    caught = []

    def catch(_: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        caught.extend(each.clone() for each in inputs[:2])
        raise StopIteration

    hook = converter.vocoder.register_forward_pre_hook(catch)
    backbone = converter.frozen_modules["phone_extractor"].backbone
    count = len(audio)
    try:
        with (
            torch.no_grad(),
            limited_history(backbone, 40),
            pytest.raises(StopIteration),
        ):
            converter(
                audio,
                target_speaker_id=torch.full((count,), 0),
                formant_shift_semitone=torch.zeros(count),
                pitch_shift_semitone=torch.zeros(count),
            )
    finally:
        hook.remove()
    features, pitch = caught
    return features, nearest_in_table(pitch)


def check(part: str, streamed: torch.Tensor, late: int, offline: torch.Tensor) -> None:
    """Compare every sample that the stream has finished, one clip at a time."""
    for ours, theirs in zip(streamed[:, late:], offline, strict=True):
        assert_matches(part, ours, theirs[: len(ours)])


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_streamed_audio_matches_the_trainer(
    chunks: str,
    dtype: torch.dtype,
    converters: dict[torch.dtype, Any],
    real_inputs: Inputs,
) -> None:
    features, pitch = real_inputs
    inputs = features.to(dtype), pitch
    assert len(features) == len(CLIPS)
    offline = offline_vocoder(converters[dtype], inputs, speaker=0)
    layer = StreamingVocoder(converters[dtype], speaker=0, seed=0)
    streamed, late = stream(layer, inputs, chunks)
    check("vocoder", streamed, late, offline)
    start = streamed[:, : late + 10 * HOP]
    check("vocoder, first 10 frames", start, late, offline)


def pitch_with_marks_on_last_samples(frames: int, seed: int) -> torch.Tensor:
    """Return a pitch that puts a mark on the last sample of every frame."""
    # A frame of 100, 200, or 300 Hz holds exactly 1, 2, or 3 cycles. So the cycle
    # is always at the same place on the last sample of a frame.
    pitch = torch.tensor([100.0, 200.0, 300.0]).repeat(frames)[:frames]
    # Frame 0 leads there: half of a 100 Hz sample step before the cycle ends.
    start = float(noise(seed, Stream.PHASE, start=0, count=1)[0])
    pitch[0] = (2 - 0.5 / HOP - start) * 24000 / (HOP - 1)

    # Check it, sample by sample.
    cycle, marks = start, []
    for sample in range(1, frames * HOP):
        step = pitch[sample // HOP].item() / 24000
        if int(cycle + step) > int(cycle):
            marks.append(sample - 1)
        cycle += step
    last_samples = range(HOP - 1, frames * HOP - 1, HOP)
    assert set(last_samples) <= set(marks)
    return pitch[None]


@torch.no_grad()
@pytest.mark.parametrize("chunks", ["1", "random"])
def test_pitch_marks_on_the_last_sample_of_a_frame_match(
    chunks: str, converters: dict[torch.dtype, Any], real_inputs: Inputs
) -> None:
    converter = converters[torch.float64]
    features = real_inputs[0][:1, :, 60:120].double()
    inputs = features, pitch_with_marks_on_last_samples(60, seed=0)
    offline = offline_vocoder(converter, inputs, speaker=0)
    layer = StreamingVocoder(converter, speaker=0, seed=0)
    streamed, late = stream(layer, inputs, chunks)
    check("vocoder, marks on last samples", streamed, late, offline)


@torch.no_grad()
def test_a_chunk_without_any_pitch_mark_matches(
    converters: dict[torch.dtype, Any], real_inputs: Inputs
) -> None:
    # At 60 Hz there is a mark every 400 samples, so many frames of 240 have none.
    converter = converters[torch.float64]
    inputs = real_inputs[0][:1, :, 60:90].double(), torch.full((1, 30), 60.0)
    offline = offline_vocoder(converter, inputs, speaker=0)
    streamed, late = stream(StreamingVocoder(converter, 0, seed=0), inputs, "1")
    check("vocoder, chunks without marks", streamed, late, offline)


@torch.no_grad()
def test_delay_is_exact_to_the_sample(
    converters: dict[torch.dtype, Any], real_inputs: Inputs
) -> None:
    converter = converters[torch.float64]
    layer = StreamingVocoder(converter, speaker=0, seed=0)
    # 20 ms in the first stage, 5 ms in the final filter, and 1 sample held back.
    assert (layer.lookahead, layer.delay_samples) == (2, 480 + 120 + 1)

    features = real_inputs[0][:1, :, 60:90].double()
    pitch = pitch_with_marks_on_last_samples(30, seed=0)
    frame = 12
    changed_features, changed_pitch = features.clone(), pitch.clone()
    changed_features[:, :, frame] += 1
    changed_pitch[:, frame] += 1

    def first_change(new_features: torch.Tensor, new_pitch: torch.Tensor) -> int:
        before, _ = stream(layer, (features, pitch), "1")
        after, _ = stream(layer, (new_features, new_pitch), "1")
        return int((after != before)[0].nonzero()[0])

    # Features frame 12 comes with chunk 13. It must change that very chunk, except
    # for its first sample. That one was held back, and belongs to the frame before.
    assert first_change(changed_features, pitch) == 13 * HOP + 1
    # Pitch frame 12 comes with chunk 15. It must change the first sample, because
    # it decides the mark on the sample that was held back. So 1 sample is needed,
    # and 1 sample is enough.
    assert first_change(features, changed_pitch) == 15 * HOP


@torch.no_grad()
def test_two_streams_do_not_mix(
    converters: dict[torch.dtype, Any], real_inputs: Inputs
) -> None:
    converter = converters[torch.float64]
    features, pitch = real_inputs
    sounds = [
        (features[i : i + 1, :, 60:100].double(), pitch[i : i + 1, 60:100])
        for i in (0, 1)
    ]
    voices = [(0, 0), (100, 7)]  # Speaker and noise seed.
    layers = [StreamingVocoder(converter, *voice) for voice in voices]
    states = [layer.initial_state(1) for layer in layers]
    outputs: list[list[torch.Tensor]] = [[], []]
    for start in range(0, 40 - 2, 2):  # The two streams take turns.
        for i, (layer, (x, hertz)) in enumerate(zip(layers, sounds, strict=True)):
            # The pitch comes 2 frames later than the features.
            late_pitch = torch.nn.functional.pad(hertz, (2, 0), value=999.0)
            places = slice(start, start + 2)
            audio, states[i] = layer.step(
                x[:, :, places], late_pitch[:, places], states[i]
            )
            outputs[i].append(audio)

    for output, inputs, (speaker, seed) in zip(outputs, sounds, voices, strict=True):
        offline = offline_vocoder(converter, inputs, speaker, seed)
        ours = torch.cat(output, dim=1)
        check("vocoder, two streams", ours, layers[0].delay_samples, offline)
