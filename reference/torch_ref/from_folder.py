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


def undo_folds(stack: Any, scaled: bool, weight_standardized: bool) -> None:
    """Set what the trainer folded into other weights back to "no change".

    The file holds a merged model (D59), so each folded value becomes 1 (or 0 for
    a shift). This works on a fresh model and on one loaded from a checkpoint.
    - Without weight standardization, each block's norm and layer scale were folded
      into its two linear layers.
    - In a `scaled` stack (the trainer's `enable_scaling`), each block's pre-scale
      and post-scale were folded into its convolution and second linear layer.
    - Each attention norm was folded into the attention's input weights.
    """
    for block in stack.convnext:
        if not weight_standardized:
            block.norm.weight.data.fill_(1.0)
            block.norm.bias.data.fill_(0.0)
            block.gamma.data.fill_(1.0)
        if scaled:
            block.pre_scale.data.fill_(1.0)
            block.post_scale.data.fill_(1.0)
            block.post_scale_weight.data.fill_(1.0)
        if block.use_mha:
            block.attn_norm.weight.data.fill_(1.0)
            block.attn_norm.bias.data.fill_(0.0)


def run_weight_standardized_layers_plain(model: Any) -> None:
    """Make each weight-standardized layer use its merged weight as it is (D67).

    The trainer's merge writes the standardized weight in place, with its gain
    folded in. Its `forward()` would standardize that weight again, which undoes
    the gain and the folded output scales.
    """
    trainer = load_trainer()
    for module in model.modules():
        if isinstance(module, (trainer.WSConv1d, trainer.WSLinear)):
            module.standardized_weight = lambda module=module: module.weight


def load_arrays(model: Any, arrays: dict[str, np.ndarray]) -> Any:
    """Put the arrays into the model, as float32, and return it ready to run."""
    state = model.state_dict()
    for name, array in arrays.items():
        value = torch.from_numpy(array.astype(np.float32))
        if ".mha.in_proj_" in name:
            value = unpack_attention_input(value)
        if ".mha.q_projection." in name:
            # The trainer scales the cross-attention query by
            # 1 / sqrt(sqrt(head_channels)) before it writes it.
            mha = model.get_submodule(name.rsplit(".", 2)[0])
            value = value * math.sqrt(math.sqrt(mha.head_qk_channels))
        if state[name].shape != value.shape:
            raise ValueError(f"{name}: shape {tuple(value.shape)} is not the model's")
        state[name] = value
    model.load_state_dict(state)
    return model.eval()


def phone_extractor_from_arrays(arrays: dict[str, np.ndarray]) -> Any:
    """Return the trainer's `PhoneExtractor` with these weights, in float32."""
    model = load_trainer().PhoneExtractor()
    model.remove_weight_norm()
    undo_folds(model.backbone, scaled=False, weight_standardized=False)
    return load_arrays(model, arrays)


def pitch_estimator_from_arrays(arrays: dict[str, np.ndarray]) -> Any:
    """Return the trainer's `PitchEstimator` with these weights, in float32."""
    model = load_trainer().PitchEstimator()
    undo_folds(model.backbone, scaled=True, weight_standardized=False)
    return load_arrays(model, arrays)


WAVEFORM_PARTS = ("embed_phone.", "embed_quantized_pitch.", "embed_pitch_features.")


def load_waveform_generator(converter: Any, arrays: dict[str, np.ndarray]) -> None:
    """Put a waveform generator's arrays into the trainer's converter, in place.

    The speaker parts are left as they are. That includes the cross-attention keys
    and values, which come from other files. Every other weight of the waveform
    generator is first set to NaN, so one that the arrays miss shows in the output.
    """
    for name, parameter in converter.named_parameters():
        ours = name.startswith(WAVEFORM_PARTS) or name.startswith("vocoder.")
        if ours and ".mha.kv_projection." not in name:
            parameter.data.fill_(math.nan)

    vocoder = converter.vocoder
    undo_folds(vocoder.prenet, scaled=True, weight_standardized=False)
    for stack in (
        vocoder.ir_generator,
        vocoder.aperiodicity_generator,
        vocoder.post_filter_generator,
    ):
        undo_folds(stack, scaled=True, weight_standardized=True)
    # The output scales were folded into the three output layers.
    vocoder.ir_scale.fill_(1.0)
    vocoder.aperiodicity_scale.fill_(1.0)
    vocoder.post_filter_scale.fill_(1.0)
    run_weight_standardized_layers_plain(converter)
    load_arrays(converter, arrays)
