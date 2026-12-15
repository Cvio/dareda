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


def phone_extractor_layout() -> Layout:
    """Return the arrays of `phone_extractor.bin`, in the order they are written."""
    hidden = HIDDEN_CHANNELS
    layout: Layout = []

    # Six strided convolutions, without a bias.
    channels = [1, hidden // 8, hidden // 4, hidden // 2, hidden, hidden, hidden]
    for number, kernel in enumerate([10, 3, 3, 3, 3, 2]):
        shape = (channels[number + 1], channels[number], kernel)
        layout.append((f"feature_extractor.conv{number}.weight", shape))

    layout += [
        ("backbone.embed.weight", (hidden, hidden, EMBED_KERNEL_SIZE)),
        ("backbone.embed.bias", (hidden,)),
        ("backbone.norm.weight", (hidden,)),
        ("backbone.norm.bias", (hidden,)),
    ]
    head_channels = hidden // HEADS
    for block in range(BLOCKS):
        name = f"backbone.convnext.{block}"
        layout += [
            # Grouped by head. Query and key are already scaled by
            # 1 / sqrt(sqrt(head_channels)).
            (f"{name}.mha.in_proj_weight", (HEADS, 3, head_channels, hidden)),
            (f"{name}.mha.in_proj_bias", (HEADS, 3, head_channels)),
            (f"{name}.mha.out_proj.weight", (hidden, hidden)),
            (f"{name}.mha.out_proj.bias", (hidden,)),
            (f"{name}.dwconv.weight", (hidden, 1, KERNEL_SIZE)),
            (f"{name}.dwconv.bias", (hidden,)),
            (f"{name}.pwconv1.weight", (INTERMEDIATE_CHANNELS, hidden)),
            (f"{name}.pwconv1.bias", (INTERMEDIATE_CHANNELS,)),
            (f"{name}.pwconv2.weight", (hidden, INTERMEDIATE_CHANNELS)),
            (f"{name}.pwconv2.bias", (hidden,)),
        ]
    layout += [
        ("backbone.final_layer_norm.weight", (hidden,)),
        ("backbone.final_layer_norm.bias", (hidden,)),
        ("head.weight", (PHONE_CHANNELS, hidden, 1)),
        ("head.bias", (PHONE_CHANNELS,)),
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
