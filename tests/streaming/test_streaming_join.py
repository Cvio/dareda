"""The streamed, joined features match what the trainer gives its vocoder."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import torch
from beatrice_ref.convert import limited_history
from beatrice_ref.streaming_join import JoinedFeatures, StreamingJoin
from beatrice_ref.streaming_layers import GRID_SHIFT, SILENT_START_FRAMES
from matching import CHUNK_SIZES, chunk_cases, CLIPS, assert_matches, cut, load_clips

FRAME = 160  # Samples in one 10 ms frame.
SHORT_HISTORY = 40  # Keeps the tests fast. The attention tests use 8 seconds.

# Speaker, pitch shift, and formant shift. The zeros come first.
# (0, 12.0, 2.0) is left out: test_joined_features_match_offline already runs it.
SETTINGS = [(0, 0.0, 0.0), (100, -12.0, -1.5), (7, 0.3, 0.5)]

pytestmark = pytest.mark.usefixtures("one_thread")


@contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """The trainer's pitch pick makes tensors of the default type."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def offline_join(
    converter: Any, audio: torch.Tensor, settings: tuple[int, float, float]
) -> JoinedFeatures:
    """Run the trainer's own forward(), and catch what reaches its vocoder."""
    caught = []

    def catch(_: Any, inputs: tuple[torch.Tensor, ...]) -> None:
        caught.append(JoinedFeatures(inputs[0].clone(), inputs[1].clone()))
        raise StopIteration  # The vocoder is slow, and not needed here.

    speaker, pitch_shift, formant_shift = settings
    backbone = converter.frozen_modules["phone_extractor"].backbone
    hook = converter.vocoder.register_forward_pre_hook(catch)
    count = len(audio)
    try:
        with limited_history(backbone, SHORT_HISTORY), pytest.raises(StopIteration):
            converter(
                audio,
                target_speaker_id=torch.full((count,), speaker),
                formant_shift_semitone=torch.full((count,), formant_shift),
                pitch_shift_semitone=torch.full((count,), pitch_shift),
            )
    finally:
        hook.remove()
    return caught[0]


def make_join(converter: Any, settings: tuple[int, float, float]) -> StreamingJoin:
    speaker, pitch_shift, formant_shift = settings
    return StreamingJoin(converter, speaker, pitch_shift, formant_shift, SHORT_HISTORY)


def stream(layer: StreamingJoin, audio: torch.Tensor, chunks: str) -> JoinedFeatures:
    """Stream whole frames of audio. Returns everything, the silent start included."""
    silence = audio.new_zeros(*audio.shape[:2], GRID_SHIFT)
    shifted = torch.cat([silence, audio], dim=2)[:, :, : audio.size(2)]
    first, state = layer.start(len(audio))
    outputs = [first]
    for chunk in cut(shifted, [size * FRAME for size in CHUNK_SIZES[chunks]]):
        output, state = layer.step(chunk, state)
        assert output.features.size(2) == chunk.size(2) // FRAME
        assert output.pitch.size(1) == chunk.size(2) // FRAME
        outputs.append(output)
    return JoinedFeatures(
        features=torch.cat([output.features for output in outputs], dim=2),
        pitch=torch.cat([output.pitch for output in outputs], dim=1),
    )


def pitch_numbers(hertz: torch.Tensor) -> torch.Tensor:
    """Return the model's pitch number for each pitch: 8 steps to a semitone."""
    return (96 * torch.log2(hertz / 55)).round()


def hertz_from_table(numbers: torch.Tensor) -> torch.Tensor:
    """Work out each pitch on its own in float64, then round it once."""
    exact = [55 * 2 ** (number / 96) for number in numbers.flatten().tolist()]
    return torch.tensor(exact, dtype=torch.float32).view(numbers.shape)


def check_join(
    converter: Any,
    dtype: torch.dtype,
    chunks: str,
    settings: tuple[int, float, float],
    most_frames: int | None = 300,
) -> None:
    """Compare on the first 3 seconds of each clip, or on whole clips with `None`."""
    audio, frames = load_clips(dtype)
    if most_frames:
        audio = audio[:, :, : most_frames * FRAME]
        frames = [min(count, most_frames) for count in frames]
    silence = audio.new_zeros(len(audio), 1, SILENT_START_FRAMES * FRAME)
    layer = make_join(converter, settings)
    with default_dtype(dtype):
        offline = offline_join(converter, torch.cat([silence, audio], dim=2), settings)
        streamed = stream(layer, audio, chunks)
    assert offline.features.dtype == dtype

    features = streamed.features[:, :, layer.lookahead :]
    pitch = streamed.pitch[:, layer.pitch_lookahead :]
    for row, count in enumerate(frames):
        # From the first silent frame on. The last frames need samples after the end.
        done = SILENT_START_FRAMES + count - layer.lookahead
        ours, theirs = features[row, :, :done], offline.features[row, :, :done]
        assert_matches("joined features", ours, theirs)
        assert_matches("joined features, first 10 frames", ours[:, :10], theirs[:, :10])
        done = SILENT_START_FRAMES + count - layer.pitch_lookahead
        ours, theirs = pitch[row, :done], offline.pitch[row, :done]
        assert torch.equal(pitch_numbers(ours), pitch_numbers(theirs)), CLIPS[row]
        # The trainer's own Hz can differ in the last digit (decision D43).
        assert torch.equal(ours, hertz_from_table(pitch_numbers(theirs))), CLIPS[row]


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize(("chunks", "dtype"), chunk_cases())
def test_joined_features_match_offline(
    chunks: str, dtype: torch.dtype, converters: dict[torch.dtype, Any]
) -> None:
    check_join(converters[dtype], dtype, chunks, settings=(0, 12.0, 2.0))


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("settings", SETTINGS)
def test_joined_features_match_offline_at_every_setting(
    settings: tuple[int, float, float],
    dtype: torch.dtype,
    converters: dict[torch.dtype, Any],
) -> None:
    check_join(converters[dtype], dtype, "random", settings)


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_joined_features_match_offline_on_whole_clips(
    dtype: torch.dtype, converters: dict[torch.dtype, Any]
) -> None:
    check_join(converters[dtype], dtype, "random", (0, 12.0, 2.0), most_frames=None)


def random_audio(frames: int) -> torch.Tensor:
    random = torch.Generator().manual_seed(1)
    return torch.randn(1, 1, frames * FRAME, generator=random) / 5


@torch.no_grad()
@pytest.mark.parametrize("pitch_shift", [0.0, 12.0, -12.0, 0.3])
def test_chunk_size_never_changes_the_pitch_in_hz(
    pitch_shift: float, converter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    estimator = converter.frozen_modules["pitch_estimator"]
    original_pick = estimator.sample_pitch
    picked = iter(())

    def pick_every_pitch(
        scores: torch.Tensor, return_features: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Go through all 447 pitches in order, however the frames are grouped.
        _, features = original_pick(scores, return_features=return_features)
        numbers = [next(picked) % 447 + 1 for _ in range(scores.size(2))]
        return torch.tensor([numbers]), features

    monkeypatch.setattr(estimator, "sample_pitch", pick_every_pitch)
    audio = random_audio(460)
    for chunks in ("1", "7", "random"):
        picked = iter(range(10_000))
        hertz = stream(make_join(converter, (0, pitch_shift, 0.0)), audio, chunks).pitch
        numbers = torch.arange(hertz.size(1)) % 447 + 1 + round(pitch_shift * 8)
        assert torch.equal(hertz[0], hertz_from_table(numbers.clamp(1, 447))), chunks


@torch.no_grad()
def test_silent_start_adds_no_delay(converter: Any) -> None:
    layer = make_join(converter, SETTINGS[0])
    # The same delay as the phone extractor alone, which has no silent start.
    assert (layer.lookahead, layer.lookahead_samples) == (1, 40)
    audio = random_audio(12)
    silent_frames = SILENT_START_FRAMES
    before = stream(layer, audio, "1").features[0, :, silent_frames:]

    def first_changed_output(sample: int) -> int:
        changed = audio.clone()
        changed[0, 0, sample] += 1
        after = stream(layer, changed, "1").features[0, :, silent_frames:]
        return int((after != before).any(dim=0).nonzero()[0])

    # After start(), output 0 comes from the first chunk. With the 120 silent samples
    # of the grid shift, chunk N ends with audio sample 160 * N + 39. A sample must
    # change the output of the very chunk that brings it, so nothing waits.
    assert first_changed_output(0) == 0
    assert first_changed_output(39) == 0
    assert first_changed_output(40) == 1
    assert first_changed_output(5 * FRAME + 39) == 5
    assert first_changed_output(5 * FRAME + 40) == 6


@torch.no_grad()
def test_two_streams_with_different_speakers_do_not_mix(converter: Any) -> None:
    audio = random_audio(8)
    silence = audio.new_zeros(1, 1, SILENT_START_FRAMES * FRAME)
    settings = [(0, 0.0, 0.0), (100, 0.0, 0.0)]
    padded = torch.cat([silence, audio], dim=2)
    expected = [offline_join(converter, padded, each).features for each in settings]

    layers = [make_join(converter, each) for each in settings]
    started = [layer.start(1) for layer in layers]
    states = [state for _, state in started]
    outputs = [[first.features] for first, _ in started]
    grid = audio.new_zeros(1, 1, GRID_SHIFT)
    shifted = torch.cat([grid, audio], dim=2)[:, :, : audio.size(2)]
    for chunk in cut(shifted, [2 * FRAME]):  # The two streams take turns.
        for i, layer in enumerate(layers):
            joined, states[i] = layer.step(chunk, states[i])
            outputs[i].append(joined.features)

    for output, theirs in zip(outputs, expected, strict=True):
        ours = torch.cat(output, dim=2)[:, :, 1:]  # The first frame is warm-up.
        assert_matches("joined features, two streams", ours, theirs[:, :, :-1])


@torch.no_grad()
def test_start_matches_when_silent_frames_have_different_pitches(
    converters: dict[torch.dtype, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    converter = converters[torch.float64]
    estimator = converter.frozen_modules["pitch_estimator"]
    original_pick = estimator.sample_pitch

    def pick_from_the_scores(
        scores: torch.Tensor, return_features: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The real pick gives every silent frame the same pitch, and that would hide
        # a mix-up. This gives each frame its own number, from 1 to 400.
        _, features = original_pick(scores, return_features=return_features)
        return (scores.abs().sum(1) * 1e3).long() % 400 + 1, features

    monkeypatch.setattr(estimator, "sample_pitch", pick_from_the_scores)
    audio = random_audio(8).double()
    silence = audio.new_zeros(1, 1, SILENT_START_FRAMES * FRAME)
    layer = make_join(converter, SETTINGS[0])
    with default_dtype(torch.float64):
        padded = torch.cat([silence, audio], dim=2)
        offline = offline_join(converter, padded, SETTINGS[0])
        streamed = stream(layer, audio, "1")
    assert len(set(offline.pitch[0, :3].tolist())) == 3

    features = streamed.features[:, :, layer.lookahead :]
    pitch = streamed.pitch[:, layer.pitch_lookahead :]
    assert_matches("joined features", features, offline.features[:, :, :-1])
    assert_matches("pitch in Hz", pitch, offline.pitch[:, :-3])


def test_untrained_formant_shift_is_rejected(converter: Any) -> None:
    with pytest.raises(ValueError, match="formant shift"):
        StreamingJoin(converter, speaker=0, formant_shift=2.5)
