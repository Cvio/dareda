"""Build the trainer's models from the arrays that `dareda.model_folder` reads.

This is how the tests check what each array means (D59). The model built here must
give the same output as the trainer's own merged float16 model.
"""

import math
from typing import Any

import numpy as np
import torch

from beatrice_ref.upstream import load_trainer


def unpack_attention_input(packed: torch.Tensor) -> torch.Tensor:
    """Undo how the trainer writes self-attention input weights or biases.

    The trainer groups them per head, [heads, 3, head_channels, ...], and scales the
    query and key by 1 / sqrt(sqrt(head_channels)) (its `dump_layer`, near line 249).
    PyTorch wants [3 * channels, ...], unscaled.
    """
    heads, parts, head_channels = packed.shape[:3]
    channels = heads * head_channels
    unpacked = packed.transpose(0, 1).reshape(parts * channels, *packed.shape[3:])
    unpacked = unpacked.clone()
    unpacked[: 2 * channels] *= math.sqrt(math.sqrt(head_channels))
    return unpacked


def phone_extractor_from_arrays(arrays: dict[str, np.ndarray]) -> Any:
    """Return the trainer's `PhoneExtractor` with these weights, in float32.

    The file holds a merged model. So weight norm is removed, the layer scale is 1,
    and every norm keeps its default of 1 and 0.
    """
    model = load_trainer().PhoneExtractor()
    model.remove_weight_norm()
    for block in model.backbone.convnext:
        block.gamma.data.fill_(1.0)

    state = model.state_dict()
    for name, array in arrays.items():
        value = torch.from_numpy(array.astype(np.float32))
        if ".mha.in_proj_" in name:
            value = unpack_attention_input(value)
        if state[name].shape != value.shape:
            raise ValueError(f"{name}: shape {tuple(value.shape)} is not the model's")
        state[name] = value
    model.load_state_dict(state)
    return model.eval()
