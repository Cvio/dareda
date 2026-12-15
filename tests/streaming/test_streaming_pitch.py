"""The streaming pitch estimator matches the trainer's offline one."""

from typing import Any

import pytest
import torch
from beatrice_ref.streaming_layers import (
    GRID_SHIFT,
    StreamingPitchEstimator,
    StreamingPitchFeatures,
)
from beatrice_ref.upstream import load_trainer
from matching import (
    CHUNK_SIZES,
    CLIPS,
    assert_matches,
    assert_same_picks,
    cut,
    load_clips,
)

FRAME = 160  # Samples in one 10 ms frame.
FEATURES = ["frequencies", "repeats", "energy"]

pytestmark = pytest.mark.usefixtures("one_thread")


def random_audio(frames: int) -> torch.Tensor:
    random = torch.Generator().manual_seed(1)
    return torch.randn(2, 1, frames * FRAME, dtype=torch.float64, generator=random) / 5


def stream(
    layer: Any, audio: torch.Tensor, chunks: str, silent_start: int = GRID_SHIFT
) -> list[torch.Tensor]:
    """Stream whole frames of audio. Returns each output, warm-up included."""
    silence = audio.new_zeros(*audio.shape[:2], silent_start)
    shifted = torch.cat([silence, audio], dim=2)[:, :, : audio.size(2)]
    state = layer.initial_state(len(audio))
    steps = []
    for chunk in cut(shifted, [size * FRAME for size in CHUNK_SIZES[chunks]]):
        *outputs, state = layer.step(chunk, state)
        assert all(output.size(2) == chunk.size(2) // FRAME for output in outputs)
        steps.append(outputs)
    return [torch.cat(output, dim=2) for output in zip(*steps, strict=True)]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_pitch_features_match_offline_from_frame_0(
    chunks: str, dtype: torch.dtype
) -> None:
    audio = random_audio(40).to(dtype)  # Loud from the first sample.
    offline = load_trainer().extract_pitch_features(audio[:, 0])
    # The first frame has no frame before it, so its phase change is zero.
    assert offline[0][:, 64:, 0].abs().max() == 0

    layer = StreamingPitchFeatures(dtype)
    streamed = stream(layer, audio, chunks)

    for name, ours, theirs in zip(FEATURES, streamed, offline, strict=True):
        ours = ours[:, :, layer.lookahead :]
        assert_matches(f"pitch feature: {name}", ours, theirs[:, :, : ours.size(2)])


def test_a_feature_frame_uses_200_samples_on_each_side() -> None:
    layer = StreamingPitchFeatures(torch.float64)
    assert layer.lookahead_samples == 200
    audio = random_audio(12)[:1]
    frame = layer.lookahead + 6  # Real frame 6 is samples 960 to 1119.

    def features(audio: torch.Tensor) -> torch.Tensor:
        _, repeats, energy = stream(layer, audio, "1")
        return torch.cat([repeats, energy], dim=1)[0, :, frame]

    def changes_the_frame(sample: int) -> bool:
        changed = audio.clone()
        changed[0, 0, sample] += 1
        return (features(changed) - features(audio)).abs().max().item() > 1e-9

    assert not changes_the_frame(759)
    assert changes_the_frame(760)
    assert changes_the_frame(1319)
    assert not changes_the_frame(1320)


@pytest.mark.parametrize("wrong_shift", [GRID_SHIFT - 1, GRID_SHIFT + 1])
def test_one_sample_more_or_less_does_not_match(wrong_shift: int) -> None:
    audio = random_audio(20)
    layer = StreamingPitchFeatures(torch.float64)
    offline = load_trainer().extract_pitch_features(audio[:, 0])
    streamed = stream(layer, audio, "1", wrong_shift)
    for ours, theirs in zip(streamed, offline, strict=True):
        ours = ours[:, :, layer.lookahead :]
        assert (ours - theirs[:, :, : ours.size(2)]).abs().max() > 1e-4


def test_pitch_features_need_whole_frames() -> None:
    layer = StreamingPitchFeatures(torch.float32)
    with pytest.raises(ValueError, match="whole frames"):
        layer.step(torch.zeros(1, 1, 100), layer.initial_state(batch_size=1))


@pytest.mark.slow
@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_real_pitch_estimator_matches_offline(
    chunks: str, dtype: torch.dtype, converters: dict[torch.dtype, Any]
) -> None:
    estimator = converters[dtype].frozen_modules["pitch_estimator"]
    audio, frames = load_clips(dtype)
    offline_scores, offline_energy = estimator(audio)
    assert offline_scores.dtype == offline_energy.dtype == dtype

    layer = StreamingPitchEstimator(estimator)
    # Pitch needs 2 frames more than the phone features' 40 samples, and energy 1.
    assert (layer.lookahead, layer.lookahead_samples) == (3, 40 + 2 * FRAME)
    assert (layer.energy_lookahead, layer.energy_lookahead_samples) == (2, 40 + FRAME)
    scores, energy = stream(layer, audio, chunks)
    scores = scores[:, :, layer.lookahead :]
    energy = energy[:, :, layer.energy_lookahead :]

    # The trainer's pick only works in float32.
    streamed_pitch, streamed_features = estimator.sample_pitch(
        scores.float(), return_features=True
    )
    offline_pitch, offline_features = estimator.sample_pitch(
        offline_scores.float(), return_features=True
    )

    for row, (clip, count) in enumerate(zip(CLIPS, frames, strict=True)):
        done = count - 3  # The last frames need samples after the end.
        ours, theirs = scores[row, :, :done], offline_scores[row, :, :done]
        assert_matches("pitch scores, samples in", ours, theirs)
        assert_matches("pitch scores, first 5 frames", ours[:, :5], theirs[:, :5])
        assert_matches(
            "energy, samples in", energy[row, :, :done], offline_energy[row, :, :done]
        )
        assert_matches(
            "pitch features, samples in",
            streamed_features[row, :, :done],
            offline_features[row, :, :done],
        )
        assert_same_picks(
            "pitch",
            clip,
            streamed_pitch[row, :done, None],
            offline_pitch[row, :done, None],
            gap_to_another_pitch(ours, theirs),
            gap_to_another_pitch(theirs, theirs),
        )


def gap_to_another_pitch(scores: torch.Tensor, offline: torch.Tensor) -> torch.Tensor:
    """Return how close each frame of [pitches, frames] came to another pick.

    The trainer picks the group of 4 neighboring pitches with the highest total
    chance, then the best pitch inside it. So the pick can change in two ways:
    another pitch wins inside the group, or a group with another best pitch wins.
    Returns the smaller of the two gaps, as a share of the winner's chance. Which
    group and which pitch won is taken from the `offline` scores.
    """

    def groups_of_4(scores: torch.Tensor) -> torch.Tensor:
        chances = scores.softmax(0).T.clone()
        chances[:, 0] = -100  # Pitch 0 means "no voice", and is never picked.
        return chances.unfold(1, 4, 1)  # [frames, groups, 4]

    offline_groups = groups_of_4(offline)
    group = offline_groups.sum(2).argmax(1, keepdim=True)
    best = offline_groups.argmax(2) + torch.arange(offline_groups.size(1))
    same_pick = best == best.gather(1, group)

    groups = groups_of_4(scores)
    totals = groups.sum(2)
    total = totals.gather(1, group)[:, 0]
    rival = totals.masked_fill(same_pick, -torch.inf).max(1).values

    place = (best.gather(1, group) - group)[:, 0]
    inside = groups[torch.arange(len(groups)), group[:, 0]]
    winner = inside.gather(1, place[:, None])[:, 0]
    second = inside.scatter(1, place[:, None], -torch.inf).max(1).values
    return torch.minimum((total - rival) / total, (winner - second) / winner)
