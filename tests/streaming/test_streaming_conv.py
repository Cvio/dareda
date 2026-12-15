"""Streaming causal convolutions match the trainer's offline ones."""

from typing import Any

import pytest
import torch
from beatrice_ref.streaming_layers import StreamingChain, StreamingConv
from beatrice_ref.upstream import load_trainer
from matching import CHUNK_SIZES, assert_matches, cut

FRAMES = 200

# (kernel, lookahead) of the causal convolutions inside the model.
MODEL_SHAPES = [(9, 0), (17, 0), (33, 0), (3, 1), (7, 2), (3, 0), (1, 0)]


def make_conv(kind: str, kernel: int, lookahead: int, dtype: torch.dtype) -> Any:
    """Return one of the trainer's two convolution classes, with random weights."""
    torch.manual_seed(0)
    layer_class = getattr(load_trainer(), kind)
    return layer_class(8, 8, kernel, delay=lookahead).to(dtype)


def random_frames(dtype: torch.dtype, batch: int = 2) -> torch.Tensor:
    random = torch.Generator().manual_seed(1)
    return torch.randn(batch, 8, FRAMES, dtype=dtype, generator=random)


@pytest.mark.parametrize(("kernel", "lookahead"), MODEL_SHAPES)
def test_layer_reports_how_far_the_trainers_filter_reaches(
    kernel: int, lookahead: int
) -> None:
    conv = make_conv("CausalConv1d", kernel, lookahead, torch.float64)
    frames = random_frames(torch.float64).requires_grad_()
    # The gradient is nonzero at exactly the input frames that output 100 uses.
    conv(frames)[:, :, 100].sum().backward()
    used = frames.grad.abs().sum(dim=(0, 1)).nonzero().flatten() - 100

    layer = StreamingConv(conv)
    assert used.max() == layer.lookahead == lookahead
    # It remembers everything behind the newest frame that it has heard.
    assert used.max() - used.min() == layer.history == kernel - 1


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
@pytest.mark.parametrize("kind", ["CausalConv1d", "WSConv1d"])
def test_streaming_conv_matches_offline(
    kind: str, chunks: str, dtype: torch.dtype
) -> None:
    frames = random_frames(dtype)
    for kernel, lookahead in MODEL_SHAPES:
        conv = make_conv(kind, kernel, lookahead, dtype)
        layer = StreamingConv(conv)
        state = layer.initial_state(batch_size=2)

        outputs = []
        for chunk in cut(frames, CHUNK_SIZES[chunks]):
            output, state = layer.step(chunk, state)
            assert output.shape == chunk.shape
            outputs.append(output)

        # The first outputs are warm-up. The last offline frames are not done yet.
        streamed = torch.cat(outputs, dim=2)[:, :, lookahead:]
        offline = conv(frames)[:, :, : FRAMES - lookahead]
        assert_matches(f"one convolution ({kind})", streamed, offline)


# Layers in a row, with lookahead in the first, middle, and last place.
# Each entry is ([(kernel, lookahead), ...], the total worked out by hand).
CHAINS = [
    ([(3, 1), (33, 0), (33, 0)], 1),  # The pitch estimator's pattern.
    ([(7, 2), (33, 0), (33, 0)], 2),  # The vocoder prenet's pattern.
    ([(17, 0), (3, 1), (33, 0), (7, 2), (9, 0), (3, 1)], 4),
]


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
@pytest.mark.parametrize(("shapes", "total"), CHAINS)
def test_chained_layers_are_late_by_exactly_their_total_lookahead(
    shapes: list[tuple[int, int]], total: int, chunks: str, dtype: torch.dtype
) -> None:
    convs = [make_conv("CausalConv1d", k, ahead, dtype) for k, ahead in shapes]
    frames = random_frames(dtype)
    offline = frames
    for conv in convs:
        offline = conv(offline)

    chain = StreamingChain([StreamingConv(conv) for conv in convs])
    assert chain.lookahead == total
    state = chain.initial_state(batch_size=2)
    outputs = []
    for chunk in cut(frames, CHUNK_SIZES[chunks]):
        output, state = chain.step(chunk, state)
        assert output.shape == chunk.shape
        outputs.append(output)
    streamed = torch.cat(outputs, dim=2)

    name = f"{len(shapes)} convolutions in a row"
    assert_matches(name, streamed[:, :, total:], offline[:, :, : FRAMES - total])
    # One frame too early or too late must not match, so the total is exact.
    for wrong in (total - 1, total + 1):
        shifted = streamed[:, :, wrong:] - offline[:, :, : FRAMES - wrong]
        assert shifted.abs().max() > 0.01 * offline.abs().max()


@torch.no_grad()
def test_two_streams_do_not_affect_each_other() -> None:
    shapes = CHAINS[2][0]
    chain = StreamingChain(
        [
            StreamingConv(make_conv("CausalConv1d", kernel, ahead, torch.float64))
            for kernel, ahead in shapes
        ]
    )
    frames = random_frames(torch.float64)
    streams = [frames, frames.flip(2)]

    alone = []
    for stream in streams:
        state, outputs = chain.initial_state(batch_size=2), []
        for chunk in cut(stream, [3]):
            output, state = chain.step(chunk, state)
            outputs.append(output)
        alone.append(torch.cat(outputs, dim=2))

    # The same two streams again, taking turns on one chain.
    states = [chain.initial_state(batch_size=2) for _ in streams]
    together = [[], []]
    for chunks in zip(*(cut(stream, [3]) for stream in streams), strict=True):
        for i, chunk in enumerate(chunks):
            output, states[i] = chain.step(chunk, states[i])
            together[i].append(output)

    for i in range(2):
        assert torch.equal(torch.cat(together[i], dim=2), alone[i])


@torch.no_grad()
def test_step_leaves_the_old_state_unchanged() -> None:
    # Then a saved state can be used again, for example to repeat one chunk.
    layer = StreamingConv(make_conv("CausalConv1d", 7, 2, torch.float64))
    _, state = layer.step(random_frames(torch.float64), layer.initial_state(2, 3))
    saved = state.past.clone()
    first, _ = layer.step(random_frames(torch.float64), state)
    second, _ = layer.step(random_frames(torch.float64), state)
    assert torch.equal(first, second)
    assert torch.equal(state.past, saved)


@torch.no_grad()
def test_step_leaves_the_callers_frames_unchanged() -> None:
    layer = StreamingConv(make_conv("CausalConv1d", 7, 2, torch.float64))
    frames = random_frames(torch.float64)
    before = frames.clone()
    # With warm-up, the layer silences some frames. It must do that on a copy.
    layer.step(frames, layer.initial_state(batch_size=2, warm_up=3))
    assert torch.equal(frames, before)
