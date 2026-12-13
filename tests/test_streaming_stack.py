"""Streaming ConvNeXt blocks and stacks match the trainer's offline ones."""

import copy
import math
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from beatrice_ref.convert import limited_history
from beatrice_ref.streaming import HISTORY_FRAMES, StreamingBlock, StreamingStack
from beatrice_ref.upstream import load_trainer
from matching import CHUNK_SIZES, assert_matches, cut, real_stacks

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

    layer = StreamingBlock(block, history_frames=4, voice=None)
    assert layer.lookahead == 0
    state = layer.initial_state(batch_size=2)
    outputs = []
    for chunk in cut(frames, CHUNK_SIZES[chunks]):
        output, state = layer.step(chunk, state)
        outputs.append(output)

    assert_matches("one block", torch.cat(outputs, dim=2), offline)


# The real stacks: (how many frames late, how many past frames one output uses).
# The phone extractor's count is for one block, with the short history used here.
SHORT_HISTORY = 40
STACKS = {
    "phone extractor": (0, SHORT_HISTORY),
    "vocoder prenet": (2, 132),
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
    stack = copy.deepcopy(real_stacks(converter)[name]).to(dtype)
    # Longer than the stack's memory, so old frames must also be dropped correctly.
    frames = windows(recorded_inputs[name, clip], past + 60).to(dtype)
    if name == "phone extractor":
        layer = StreamingStack(stack, history_frames=SHORT_HISTORY)
        with limited_history(stack, SHORT_HISTORY):
            offline = stack(frames)
    elif name == "vocoder prenet":
        voice = converter.key_value_speaker_embedding.weight[0].view(1, 384, 128)
        layer = StreamingStack(stack, voice=voice.to(dtype))
        offline = stack(frames, voice.to(dtype).expand(len(frames), -1, -1))
    else:
        layer = StreamingStack(stack)
        offline = stack(frames)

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


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_phone_extractor_matches_offline_past_its_full_history(
    dtype: torch.dtype,
    converter: Any,
    recorded_inputs: dict[tuple[str, str], torch.Tensor],
) -> None:
    name = "phone extractor"
    stack = copy.deepcopy(real_stacks(converter)[name]).to(dtype)
    # Both clips in a row: 13.7 seconds, well past the 8 seconds it may look back.
    clips = [recorded_inputs[name, clip] for clip in ("speech", "sung_scale")]
    frames = torch.cat(clips, dim=2).to(dtype)
    assert frames.size(2) > HISTORY_FRAMES + 500
    with limited_history(stack, HISTORY_FRAMES):
        offline = stack(frames)
    assert not torch.allclose(offline, stack(frames)), "the limit changed nothing"

    layer = StreamingStack(stack)
    state = layer.initial_state(batch_size=1)
    outputs = []
    for chunk in cut(frames, CHUNK_SIZES["random"]):
        output, state = layer.step(chunk, state)
        outputs.append(output)

    assert_matches("phone extractor, 8 s", torch.cat(outputs, dim=2), offline)
