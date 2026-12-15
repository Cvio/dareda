"""Build the trainer's models from the arrays that `dareda.model_folder` reads.

This is how the tests check what each array means (D59). The model built here must
give the same output as the trainer's own merged float16 model.
"""

import math
from typing import Any

import numpy as np
import torch

from torch_ref.upstream import load_trainer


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


def undo_folds(stack: Any, scaled: bool) -> None:
    """Set what the trainer folded into other weights back to "no change".

    The file holds a merged model (D59). Every norm keeps its default of 1 and 0.
    Each block's layer scale is 1. If the stack is `scaled` (the trainer's
    `enable_scaling`), each block's pre-scale and post-scale are 1 too.
    """
    for block in stack.convnext:
        block.gamma.data.fill_(1.0)
        if scaled:
            block.pre_scale.data.fill_(1.0)
            block.post_scale.data.fill_(1.0)
            block.post_scale_weight.data.fill_(1.0)


def load_arrays(model: Any, arrays: dict[str, np.ndarray]) -> Any:
    """Put the arrays into the model, as float32, and return it ready to run."""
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


def phone_extractor_from_arrays(arrays: dict[str, np.ndarray]) -> Any:
    """Return the trainer's `PhoneExtractor` with these weights, in float32."""
    model = load_trainer().PhoneExtractor()
    model.remove_weight_norm()
    undo_folds(model.backbone, scaled=False)
    return load_arrays(model, arrays)


def pitch_estimator_from_arrays(arrays: dict[str, np.ndarray]) -> Any:
    """Return the trainer's `PitchEstimator` with these weights, in float32."""
    model = load_trainer().PitchEstimator()
    undo_folds(model.backbone, scaled=True)
    return load_arrays(model, arrays)
