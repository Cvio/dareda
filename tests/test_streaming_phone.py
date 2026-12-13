"""The streaming phone extractor matches the trainer's offline one."""

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from beatrice_ref.convert import limited_history
from beatrice_ref.converter import PRETRAINED_FOLDER, load_converter
from beatrice_ref.files import read_clip
from beatrice_ref.streaming import (
    GRID_SHIFT,
    HISTORY_FRAMES,
    StreamingFrontEnd,
    StreamingPhoneExtractor,
)
from beatrice_ref.upstream import load_trainer
from conftest import CLIPS_FOLDER
from matching import (
    CHUNK_SIZES,
    CodebookMargin,
    assert_matches,
    codebook_margins,
    cut,
)

FRAME = 160  # Samples in one 10 ms frame.


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """Sharing tiny chunks between CPU threads makes these tests much slower."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def make_front_end() -> Any:
    """Return a small front end with random weights."""
    torch.manual_seed(0)
    return load_trainer().FeatureExtractor(16).eval()


def random_audio(frames: int, dtype: torch.dtype) -> torch.Tensor:
    random = torch.Generator().manual_seed(1)
    return torch.randn(2, 1, frames * FRAME, dtype=dtype, generator=random)


def stream(
    layer: Any, audio: torch.Tensor, chunks: str, silent_start: int = GRID_SHIFT
) -> torch.Tensor:
    """Stream whole frames of audio, and return the frames that are finished.

    The last frame of `audio` never finishes, because it needs samples after the end.
    """
    silence = audio.new_zeros(*audio.shape[:2], silent_start)
    shifted = torch.cat([silence, audio], dim=2)[:, :, : audio.size(2)]
    state = layer.initial_state(len(audio))
    outputs = []
    for chunk in cut(shifted, [size * FRAME for size in CHUNK_SIZES[chunks]]):
        output, state = layer.step(chunk, state)
        assert output.size(2) == chunk.size(2) // FRAME
        outputs.append(output)
    return torch.cat(outputs, dim=2)[:, :, layer.lookahead :]


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_front_end_matches_offline(chunks: str, dtype: torch.dtype) -> None:
    front_end = make_front_end().to(dtype)
    audio = random_audio(50, dtype)
    streamed = stream(StreamingFrontEnd(front_end), audio, chunks)
    assert_matches("phone front end", streamed, front_end(audio)[:, :, :-1])


@torch.no_grad()
def test_a_frame_uses_40_samples_on_each_side() -> None:
    layer = StreamingFrontEnd(make_front_end().double())
    audio = random_audio(10, torch.float64)[:1]
    before = stream(layer, audio, "1")[0, :, 5]  # Frame 5 is samples 800 to 959.

    def changes_frame_5(sample: int) -> bool:
        changed = audio.clone()
        changed[0, 0, sample] += 1
        return not torch.equal(stream(layer, changed, "1")[0, :, 5], before)

    assert not changes_frame_5(759)
    assert changes_frame_5(760)
    assert changes_frame_5(999)
    assert not changes_frame_5(1000)


@torch.no_grad()
def test_a_frame_is_ready_exactly_40_samples_after_it_ends() -> None:
    front_end = make_front_end().double()
    layer = StreamingFrontEnd(front_end)
    assert layer.lookahead_samples == 40
    audio = random_audio(7, torch.float64)
    offline = front_end(audio)

    # Give only the first 1000 samples: frame 5 ends at 960, plus 40.
    silence = audio.new_zeros(2, 1, GRID_SHIFT)
    output, _ = layer.step(
        torch.cat([silence, audio[:, :, :1000]], dim=2),
        layer.initial_state(batch_size=2),
    )
    assert output.size(2) == 7  # 1 warm-up frame, then frames 0 to 5.
    torch.testing.assert_close(output[:, :, 1:], offline[:, :, :6], atol=1e-9, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize("wrong_shift", [GRID_SHIFT - 1, GRID_SHIFT + 1])
def test_one_sample_more_or_less_does_not_match(wrong_shift: int) -> None:
    front_end = make_front_end().double()
    audio = random_audio(20, torch.float64)
    streamed = stream(StreamingFrontEnd(front_end), audio, "1", wrong_shift)
    assert (streamed - front_end(audio)[:, :, :-1]).abs().max() > 1e-3


def test_front_end_needs_whole_frames() -> None:
    layer = StreamingFrontEnd(make_front_end())
    with pytest.raises(ValueError, match="whole frames"):
        layer.step(torch.zeros(1, 1, 100), layer.initial_state(batch_size=1))


# The real phone extractor, with its real weights and real audio.

CLIPS = ["speech", "sung_scale", "silence_then_voice"]
SHORT_HISTORY = 40  # Keeps the tests fast. Another test uses the full 8 seconds.


@pytest.fixture(scope="module")
def converters(converter: Any) -> dict[torch.dtype, Any]:
    """The real model in each number type. The float64 one is a separate copy."""
    exact = load_converter(PRETRAINED_FOLDER).double()
    # The trainer keeps these in a plain dict, so `double()` skips them.
    for module in exact.frozen_modules.values():
        module.double()
    return {torch.float32: converter, torch.float64: exact}


def load_clips(dtype: torch.dtype) -> tuple[torch.Tensor, list[int]]:
    """Return all clips as one batch, and how many frames each clip has.

    Shorter clips get silence at the end.
    """
    clips = [torch.from_numpy(read_clip(CLIPS_FOLDER / f"{c}.wav")) for c in CLIPS]
    frames = [len(clip) // FRAME for clip in clips]
    batch = torch.zeros(len(clips), 1, max(frames) * FRAME, dtype=dtype)
    for row, clip, count in zip(batch, clips, frames, strict=True):
        row[0, : count * FRAME] = clip[: count * FRAME]
    return batch, frames


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_real_phone_extractor_matches_offline(
    chunks: str, dtype: torch.dtype, converters: dict[torch.dtype, Any]
) -> None:
    converter = converters[dtype]
    converter.vq.set_target_speaker_ids(None)  # Compare before the codebook.
    phone_extractor = converter.frozen_modules["phone_extractor"]
    audio, frames = load_clips(dtype)
    with limited_history(phone_extractor.backbone, SHORT_HISTORY):
        offline = phone_extractor(audio, return_stats=False)
    assert offline.dtype == dtype

    layer = StreamingPhoneExtractor(phone_extractor, history_frames=SHORT_HISTORY)
    assert (layer.lookahead, layer.lookahead_samples) == (1, 40)
    streamed = stream(layer, audio, chunks)

    for row, count in enumerate(frames):
        part = "phone extractor, samples in"
        done = count - 1  # The last frame needs samples after the end.
        assert_matches(part, streamed[row, :, :done], offline[row, :, :done])
        # The start on its own, so a small error there cannot hide in a long clip.
        assert_matches(
            "phone extractor, first 5 frames", streamed[row, :, :5], offline[row, :, :5]
        )


def codebook_scores(vq: Any, phone: torch.Tensor) -> torch.Tensor:
    """Return how close each frame of [channels, frames] is to each codebook entry.

    Speaker 0's codebook. Shape [frames, entries], higher is closer.
    """
    directions = torch.nn.functional.normalize(phone, dim=0, eps=1e-6)
    return directions.T @ vq.codebooks[0].to(phone.dtype).T


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_codebook_picks_match_offline(
    dtype: torch.dtype, converters: dict[torch.dtype, Any]
) -> None:
    converter = converters[dtype]
    vq = converter.vq
    phone_extractor = converter.frozen_modules["phone_extractor"]
    audio, frames = load_clips(dtype)
    layer = StreamingPhoneExtractor(phone_extractor)  # The full 8 seconds.

    def run(speaker: int | None) -> tuple[torch.Tensor, torch.Tensor]:
        ids = None if speaker is None else torch.full((len(CLIPS),), speaker)
        vq.set_target_speaker_ids(ids)
        with limited_history(phone_extractor.backbone, HISTORY_FRAMES):
            offline = phone_extractor(audio, return_stats=False)
        assert offline.dtype == dtype
        return stream(layer, audio, "random"), offline

    streamed_before, offline_before = run(speaker=None)
    streamed_after, offline_after = run(speaker=0)

    for row, (clip, count) in enumerate(zip(CLIPS, frames, strict=True)):
        done = count - 1
        streamed_scores = codebook_scores(vq, streamed_before[row, :, :done])
        offline_scores = codebook_scores(vq, offline_before[row, :, :done])
        streamed_picks = streamed_scores.topk(4).indices.sort().values
        offline_picks = offline_scores.topk(4).indices.sort().values
        flipped = (streamed_picks != offline_picks).any(dim=1).nonzero().flatten()
        assert not len(flipped), f"{clip}: other picks in frames {flipped.tolist()}"

        # The trainer's codebook really uses these picks: it returns their average.
        average = vq.codebooks[0].to(dtype)[offline_picks].mean(dim=1).T
        torch.testing.assert_close(average, offline_after[row, :, :done])

        assert_matches(
            "phone extractor, after codebook",
            streamed_after[row, :, :done],
            offline_after[row, :, :done],
        )

        # A pick flips when rounding closes the gap between the 4th and 5th nearest.
        best = offline_scores.topk(5)
        gap = best.values[:, 3] - best.values[:, 4]
        streamed_best = streamed_scores.gather(1, best.indices)
        streamed_gap = streamed_best[:, 3] - streamed_best[:, 4]
        codebook_margins.append(
            CodebookMargin(
                clip=clip,
                dtype=str(dtype).removeprefix("torch."),
                smallest_gap=gap.min().item(),
                used=((streamed_gap - gap).abs() / gap).max().item(),
            )
        )
