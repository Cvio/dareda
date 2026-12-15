"""Read the model files that the Beatrice 2 trainer writes (D60).

The trainer's export writes raw float16 numbers, little-endian, one array after
another (D59). The file holds no names and no shapes. So the layout of each file
is written down here, in the same order as the trainer's `dump()` methods.
"""

import math
from pathlib import Path

import numpy as np

FLOAT16 = np.dtype("<f2")

# One array in a file: its name in the trainer's model, and its shape.
Layout = list[tuple[str, tuple[int, ...]]]

# The phone extractor's sizes: the defaults of the trainer's `PhoneExtractor`.
PHONE_CHANNELS = 128
HIDDEN_CHANNELS = 128
INTERMEDIATE_CHANNELS = 3 * HIDDEN_CHANNELS
EMBED_KERNEL_SIZE = 9
KERNEL_SIZE = 17
BLOCKS = 20
HEADS = 4

# The pitch estimator (the trainer's `PitchEstimator` defaults).
PITCH_INSTFREQ_CHANNELS = 192
PITCH_CORR_CHANNELS = 256
PITCH_BINS = 448
PITCH_CHANNELS = 192
PITCH_INTERMEDIATE_CHANNELS = 2 * PITCH_CHANNELS
PITCH_BLOCKS = 9
PITCH_EMBED_KERNEL_SIZE = 3
PITCH_KERNEL_SIZE = 33


def convnext_stack_layout(
    prefix: str,
    channels: int,
    intermediate_channels: int,
    blocks: int,
    embed_kernel_size: int,
    kernel_size: int,
    attention_heads: int,
) -> Layout:
    """Return the arrays of one ConvNeXt stack, in the order the trainer writes them.

    Both the phone extractor and the pitch estimator use this stack. Their only
    difference in the file is self-attention: `attention_heads` is 0 for none.
    Norms and scales folded into other weights by the trainer change no shapes.
    """
    layout: Layout = [
        (f"{prefix}.embed.weight", (channels, channels, embed_kernel_size)),
        (f"{prefix}.embed.bias", (channels,)),
        (f"{prefix}.norm.weight", (channels,)),
        (f"{prefix}.norm.bias", (channels,)),
    ]
    for block in range(blocks):
        name = f"{prefix}.convnext.{block}"
        if attention_heads:
            head_channels = channels // attention_heads
            layout += [
                # Grouped by head. Query and key are already scaled by
                # 1 / sqrt(sqrt(head_channels)).
                (
                    f"{name}.mha.in_proj_weight",
                    (attention_heads, 3, head_channels, channels),
                ),
                (f"{name}.mha.in_proj_bias", (attention_heads, 3, head_channels)),
                (f"{name}.mha.out_proj.weight", (channels, channels)),
                (f"{name}.mha.out_proj.bias", (channels,)),
            ]
        layout += [
            (f"{name}.dwconv.weight", (channels, 1, kernel_size)),
            (f"{name}.dwconv.bias", (channels,)),
            (f"{name}.pwconv1.weight", (intermediate_channels, channels)),
            (f"{name}.pwconv1.bias", (intermediate_channels,)),
            (f"{name}.pwconv2.weight", (channels, intermediate_channels)),
            (f"{name}.pwconv2.bias", (channels,)),
        ]
    layout += [
        (f"{prefix}.final_layer_norm.weight", (channels,)),
        (f"{prefix}.final_layer_norm.bias", (channels,)),
    ]
    return layout


def phone_extractor_layout() -> Layout:
    """Return the arrays of `phone_extractor.bin`, in the order they are written."""
    hidden = HIDDEN_CHANNELS
    layout: Layout = []

    # Six strided convolutions, without a bias.
    channels = [1, hidden // 8, hidden // 4, hidden // 2, hidden, hidden, hidden]
    for number, kernel in enumerate([10, 3, 3, 3, 3, 2]):
        shape = (channels[number + 1], channels[number], kernel)
        layout.append((f"feature_extractor.conv{number}.weight", shape))

    layout += convnext_stack_layout(
        "backbone",
        channels=hidden,
        intermediate_channels=INTERMEDIATE_CHANNELS,
        blocks=BLOCKS,
        embed_kernel_size=EMBED_KERNEL_SIZE,
        kernel_size=KERNEL_SIZE,
        attention_heads=HEADS,
    )
    layout += [
        ("head.weight", (PHONE_CHANNELS, hidden, 1)),
        ("head.bias", (PHONE_CHANNELS,)),
    ]
    return layout


def pitch_estimator_layout() -> Layout:
    """Return the arrays of `pitch_estimator.bin`, in the order they are written."""
    channels = PITCH_CHANNELS
    layout: Layout = []
    # Two small input layers for each kind of pitch feature.
    kinds = (("instfreq", PITCH_INSTFREQ_CHANNELS), ("corr", PITCH_CORR_CHANNELS))
    for kind, inputs in kinds:
        layout += [
            (f"{kind}_embed_0.weight", (channels, inputs, 1)),
            (f"{kind}_embed_0.bias", (channels,)),
            (f"{kind}_embed_1.weight", (channels, channels, 1)),
            (f"{kind}_embed_1.bias", (channels,)),
        ]
    layout += convnext_stack_layout(
        "backbone",
        channels=channels,
        intermediate_channels=PITCH_INTERMEDIATE_CHANNELS,
        blocks=PITCH_BLOCKS,
        embed_kernel_size=PITCH_EMBED_KERNEL_SIZE,
        kernel_size=PITCH_KERNEL_SIZE,
        attention_heads=0,
    )
    layout += [
        ("head.weight", (PITCH_BINS, channels, 1)),
        ("head.bias", (PITCH_BINS,)),
    ]
    return layout


def read_arrays(path: Path, layout: Layout) -> dict[str, np.ndarray]:
    """Read every array of a model file, named and shaped as `layout` says.

    Raises ValueError if the file is not exactly the size the layout needs.
    The arrays are read-only views of the file's bytes.
    """
    data = path.read_bytes()
    expected = sum(math.prod(shape) for _, shape in layout) * FLOAT16.itemsize
    if len(data) != expected:
        raise ValueError(f"{path.name}: expected {expected} bytes, got {len(data)}")

    arrays = {}
    offset = 0
    for name, shape in layout:
        count = math.prod(shape)
        flat = np.frombuffer(data, dtype=FLOAT16, count=count, offset=offset)
        arrays[name] = flat.reshape(shape)
        offset += count * FLOAT16.itemsize
    return arrays


def read_phone_extractor(path: Path) -> dict[str, np.ndarray]:
    """Read `phone_extractor.bin`."""
    return read_arrays(path, phone_extractor_layout())


def read_pitch_estimator(path: Path) -> dict[str, np.ndarray]:
    """Read `pitch_estimator.bin`."""
    return read_arrays(path, pitch_estimator_layout())
