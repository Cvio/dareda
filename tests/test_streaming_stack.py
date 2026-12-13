"""Streaming ConvNeXt blocks and stacks match the trainer's offline ones."""

import copy
import math
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from beatrice_ref.streaming import StreamingBlock, StreamingStack
from beatrice_ref.upstream import load_trainer
from matching import CHUNK_SIZES, assert_matches, attention_free_stacks, cut

FRAMES = 200


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    """Sharing tiny chunks between CPU threads makes these tests 8 times slower."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def make_block(**settings: Any) -> Any:
    """Return one of the trainer's blocks, with random weights and scales."""
    torch.manual_seed(0)
    block = load_trainer().ConvNeXtBlock(
        channels=8,
        intermediate_channels=16,
        layer_scale_init_value=0.5,
        kernel_size=33,
        **settings,
    )
    return block.eval()


# The trainer builds its attention-free blocks in these two styles.
STYLES = {
    "layer norm": {"use_weight_standardization": False},
    "weight standardization": {"use_weight_standardization": True},
}


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
@pytest.mark.parametrize("scaling", [True, False])
@pytest.mark.parametrize("style", STYLES)
def test_streaming_block_matches_offline(
    style: str, scaling: bool, chunks: str, dtype: torch.dtype
) -> None:
    block = make_block(
        **STYLES[style], enable_scaling=scaling, pre_scale=0.7, post_scale=0.6
    )
    if scaling:
        block.post_scale_weight.fill_(1.3)
    block.to(dtype)
    random = torch.Generator().manual_seed(1)
    frames = torch.randn(2, 8, FRAMES, dtype=dtype, generator=random)
    offline = block(frames)

    layer = StreamingBlock(block)
    assert layer.lookahead == 0
    state = layer.initial_state(batch_size=2)
    outputs = []
    for chunk in cut(frames, CHUNK_SIZES[chunks]):
        output, state = layer.step(chunk, state)
        outputs.append(output)

    assert_matches("one block", torch.cat(outputs, dim=2), offline)


@pytest.mark.parametrize(
    "attention",
    [
        {"use_mha": True},
        {
            "use_mha": True,
            "cross_attention": True,
            "attention_channels": 8,
            "kv_channels": 8,
        },
    ],
)
def test_attention_blocks_are_refused_until_they_are_supported(
    attention: dict[str, Any],
) -> None:
    with pytest.raises(NotImplementedError, match="attention"):
        StreamingBlock(make_block(**attention))


# The real stacks: (how many frames late, how many past frames one output uses).
STACKS = {
    "pitch estimator": (1, 289),
    "vocoder pulse shapes": (0, 66),
    "vocoder noise levels": (0, 34),
    "vocoder post-filter": (0, 34),
}


def windows(frames: torch.Tensor, length: int) -> torch.Tensor:
    """Cut [1, channels, frames] into windows that cover every frame.

    They become a batch, so one test run streams them all side by side.
    """
    last_start = frames.size(2) - length
    count = math.ceil(frames.size(2) / length)
    starts = torch.linspace(0, last_start, count).long().tolist()
    return torch.cat([frames[:, :, start : start + length] for start in starts])


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("chunks", CHUNK_SIZES)
@pytest.mark.parametrize("clip", ["sung_scale", "speech"])
@pytest.mark.parametrize("name", STACKS)
def test_real_stack_matches_offline_and_is_late_by_its_lookahead(
    name: str,
    clip: str,
    chunks: str,
    dtype: torch.dtype,
    converter: Any,
    recorded_inputs: dict[tuple[str, str], torch.Tensor],
) -> None:
    late, past = STACKS[name]
    # A copy, because changing the precision would change the shared model.
    stack = copy.deepcopy(attention_free_stacks(converter)[name]).to(dtype)
    # Longer than the stack's memory, so old frames must also be dropped correctly.
    frames = windows(recorded_inputs[name, clip], past + 60).to(dtype)
    offline = stack(frames)

    layer = StreamingStack(stack)
    assert layer.lookahead == late
    state = layer.initial_state(batch_size=len(frames))
    outputs = []
    for chunk in cut(frames, CHUNK_SIZES[chunks]):
        output, state = layer.step(chunk, state)
        assert output.size(2) == chunk.size(2)
        outputs.append(output)
    streamed = torch.cat(outputs, dim=2)

    finished = frames.size(2) - late
    assert_matches(name, streamed[:, :, late:], offline[:, :, :finished])
