"""Streaming attention matches the trainer's offline attention."""

from typing import Any

import pytest
import torch
from beatrice_ref.convert import limited_history
from beatrice_ref.streaming_layers import StreamingAttention, StreamingStack
from beatrice_ref.upstream import load_trainer
from matching import CHUNK_SIZES, assert_matches, cut

FRAMES = 200
HISTORY = 40  # Short, so the tests are fast and old frames are dropped early.


def make_stack(**settings: Any) -> Any:
    """Return a small stack with attention and random weights."""
    torch.manual_seed(0)
    defaults = {
        "in_channels": 8,
        "channels": 8,
        "intermediate_channels": 16,
        "n_blocks": 2,
        "delay": 0,
        "embed_kernel_size": 7,
        "kernel_size": 17,
        "use_mha": True,
    }
    return load_trainer().ConvNeXtStack(**(defaults | settings)).eval()


def random_frames(dtype: torch.dtype, channels: int = 8) -> torch.Tensor:
    random = torch.Generator().manual_seed(1)
    return torch.randn(2, channels, FRAMES, dtype=dtype, generator=random)


def stream(layer: Any, frames: torch.Tensor, chunks: str, warm_up: int = 0) -> Any:
    state = layer.initial_state(len(frames), warm_up)
    outputs = []
    for chunk in cut(frames, CHUNK_SIZES[chunks]):
        output, state = layer.step(chunk, state)
        assert output.shape[2] == chunk.shape[2]
        outputs.append(output)
    return torch.cat(outputs, dim=2)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_self_attention_matches_offline(chunks: str, dtype: torch.dtype) -> None:
    # 200 frames with a history of 40: the start has too little history, and the
    # rest has too much. Both must match.
    attention = make_stack().convnext[0].mha.to(dtype)
    frames = random_frames(dtype)
    # The trainer's way: 4 groups, each holding every 4th frame.
    groups = torch.cat([frames[:, :, i::4] for i in range(4)]).transpose(1, 2)
    hidden = torch.ones(50, 50, dtype=torch.bool)
    hidden = hidden.triu(1) | hidden.tril(-HISTORY // 4)
    grouped, _ = attention(groups, groups, groups, attn_mask=hidden)
    offline = torch.zeros_like(frames)
    for i in range(4):
        offline[:, :, i::4] = grouped[2 * i : 2 * i + 2].transpose(1, 2)

    layer = StreamingAttention(attention, HISTORY)
    assert_matches("self-attention", stream(layer, frames, chunks), offline)


@torch.no_grad()
def test_a_warm_up_frame_sees_only_itself() -> None:
    # PyTorch hides the trouble when a frame sees nothing. ONNX Runtime may not.
    attention = make_stack().convnext[0].mha.double()
    frame = random_frames(torch.float64)[:, :, :1]
    alone = frame.transpose(1, 2)
    expected, _ = attention(alone, alone, alone)

    layer = StreamingAttention(attention, HISTORY)
    output, _ = layer.step(frame, layer.initial_state(batch_size=2, warm_up=1))

    torch.testing.assert_close(output, expected.transpose(1, 2), atol=1e-9, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
@pytest.mark.parametrize("late", [0, 2])
def test_stack_with_self_attention_matches_offline(
    late: int, chunks: str, dtype: torch.dtype
) -> None:
    # With lookahead, the attention also receives warm-up frames. It must skip them.
    stack = make_stack(delay=late).to(dtype)
    frames = random_frames(dtype)
    with limited_history(stack, HISTORY):
        offline = stack(frames)

    layer = StreamingStack(stack, history_frames=HISTORY)
    assert layer.lookahead == late
    streamed = stream(layer, frames, chunks)[:, :, late:]
    part = "small stack, self-attention"
    assert_matches(part, streamed, offline[:, :, : FRAMES - late])


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
def test_stack_with_cross_attention_matches_offline(
    chunks: str, dtype: torch.dtype
) -> None:
    stack = make_stack(delay=2, cross_attention=True, kv_channels=12).to(dtype)
    for block in stack.convnext:
        block.mha.dropout = 0.0  # As in `load_converter()`.
    frames = random_frames(dtype)
    voice = torch.randn(
        1, 30, 12, dtype=dtype, generator=torch.Generator().manual_seed(2)
    )
    offline = stack(frames, voice.expand(2, -1, -1))

    layer = StreamingStack(stack, voice=voice)
    state = layer.initial_state(batch_size=2)
    assert all(block.attention is None for block in state.blocks), "it needs no memory"
    streamed = stream(layer, frames, chunks)[:, :, 2:]
    assert_matches("small stack, cross-attention", streamed, offline[:, :, :-2])


def test_cross_attention_needs_a_voice() -> None:
    stack = make_stack(cross_attention=True, kv_channels=12)
    with pytest.raises(ValueError, match="voice"):
        StreamingStack(stack)


@pytest.mark.parametrize("history", [0, -4, 10])
def test_history_must_be_a_positive_multiple_of_4(history: int) -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        StreamingStack(make_stack(), history_frames=history)
    with pytest.raises(ValueError, match="multiple of 4"):
        with limited_history(make_stack(), history):
            pass
