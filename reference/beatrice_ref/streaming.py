"""Streaming versions of the trainer's layers.

Each layer holds only fixed weights. Its memory is a separate, named state that goes
into `step()` and comes back out, so nothing is hidden and two streams never mix.

A layer with lookahead runs late, so its first outputs are warm-up, not real frames.
The offline code has silence there. So each layer is told how many warm-up frames
will reach it, and it replaces them with silence before it remembers them.
"""

from typing import Any, NamedTuple

import torch

from beatrice_ref.upstream import load_trainer


class ConvState(NamedTuple):
    """What a causal convolution remembers between chunks."""

    past: torch.Tensor  # [batch, channels, history], the newest input frames.
    warm_up_left: int  # How many of the next input frames are still warm-up.


class StreamingConv:
    """A streaming `CausalConv1d` or `WSConv1d`.

    history: how many past input frames it remembers.
    lookahead: how many future frames an output needs. Its outputs come this many
        frames late, so the first `lookahead` outputs of a stream are warm-up.
    """

    def __init__(self, conv: Any) -> None:
        # The model has no other strides or dilations, so they are not supported.
        assert conv.stride == (1,) and conv.dilation == (1,)
        standardized = isinstance(conv, load_trainer().WSConv1d)
        self.weight = conv.standardized_weight() if standardized else conv.weight
        self.bias = conv.bias
        self.groups = conv.groups
        self.channels = conv.in_channels
        self.history = conv.kernel_size[0] - 1
        self.lookahead = self.history - conv.padding[0]

    def initial_state(self, batch_size: int, warm_up: int = 0) -> ConvState:
        """Return the state for a new stream: silence before the first real frame.

        warm_up: the total lookahead of all layers before this one.
        """
        shape = (batch_size, self.channels, self.history)
        return ConvState(past=self.weight.new_zeros(shape), warm_up_left=warm_up)

    def step(
        self, chunk: torch.Tensor, state: ConvState
    ) -> tuple[torch.Tensor, ConvState]:
        """Filter [batch, channels, frames]. Any number of frames works."""
        silent = min(state.warm_up_left, chunk.size(2))
        if silent:
            chunk = chunk.clone()  # The caller's chunk stays as it was.
            chunk[:, :, :silent] = 0

        frames = torch.cat([state.past, chunk], dim=2)
        output = torch.nn.functional.conv1d(
            frames, self.weight, self.bias, groups=self.groups
        )
        new_state = ConvState(
            past=frames[:, :, frames.size(2) - self.history :],
            warm_up_left=state.warm_up_left - silent,
        )
        return output, new_state


class StreamingChain:
    """Streaming layers in a row: each one's output is the next one's input.

    lookahead: the delays add up, so the chain is late by the sum.
    """

    def __init__(self, layers: list[Any]) -> None:
        self.layers = layers
        self.lookahead = sum(layer.lookahead for layer in layers)

    def initial_state(self, batch_size: int, warm_up: int = 0) -> tuple[Any, ...]:
        """Return one state per layer. `warm_up` is the lookahead before the chain."""
        states = []
        for layer in self.layers:
            states.append(layer.initial_state(batch_size, warm_up))
            warm_up += layer.lookahead
        return tuple(states)

    def step(
        self, chunk: torch.Tensor, state: tuple[Any, ...]
    ) -> tuple[torch.Tensor, tuple[Any, ...]]:
        """Run [batch, channels, frames] through every layer."""
        new_states = []
        for layer, layer_state in zip(self.layers, state, strict=True):
            chunk, new_state = layer.step(chunk, layer_state)
            new_states.append(new_state)
        return chunk, tuple(new_states)
