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


class StreamingBlock:
    """A streaming `ConvNeXtBlock`, for blocks without attention.

    Only its convolution looks at other frames, so that is its only state.
    """

    def __init__(self, block: Any) -> None:
        if block.use_mha:
            raise NotImplementedError("blocks with attention cannot stream yet")
        self.block = block
        self.conv = StreamingConv(block.dwconv)
        self.lookahead = self.conv.lookahead

    def initial_state(self, batch_size: int, warm_up: int = 0) -> ConvState:
        return self.conv.initial_state(batch_size, warm_up)

    def step(
        self, chunk: torch.Tensor, state: ConvState
    ) -> tuple[torch.Tensor, ConvState]:
        """Run [batch, channels, frames] through the block."""
        block = self.block
        # Same order as ConvNeXtBlock.forward(), trainer lines 629 to 643.
        x = chunk
        if block.enable_scaling:
            x = x * block.pre_scale
        x, new_state = self.conv.step(x, state)
        x = x.transpose(1, 2)
        x = block.norm(x)
        x = block.pwconv1(x)
        x = torch.nn.functional.gelu(x, approximate="tanh")
        x = block.pwconv2(x)
        if not block.use_weight_standardization:
            x = x * block.gamma
        if block.enable_scaling:
            x = x * (block.post_scale * block.post_scale_weight)
        x = x.transpose(1, 2)
        # The convolution has no lookahead, so `x` and `chunk` hold the same frames.
        return x + chunk, new_state


class StackState(NamedTuple):
    """What a ConvNeXt stack remembers between chunks."""

    embed: ConvState  # For the convolution at the input.
    blocks: tuple[ConvState, ...]  # One for each block, in order.


class StreamingStack:
    """A streaming `ConvNeXtStack`, for stacks without attention.

    lookahead: the total of the input convolution and every block.
    """

    def __init__(self, stack: Any) -> None:
        self.stack = stack
        self.embed = StreamingConv(stack.embed)
        self.blocks = StreamingChain([StreamingBlock(b) for b in stack.convnext])
        self.lookahead = self.embed.lookahead + self.blocks.lookahead

    def initial_state(self, batch_size: int, warm_up: int = 0) -> StackState:
        """Return the state for a new stream. `warm_up` is the lookahead before it."""
        return StackState(
            embed=self.embed.initial_state(batch_size, warm_up),
            blocks=self.blocks.initial_state(
                batch_size, warm_up + self.embed.lookahead
            ),
        )

    def step(
        self, chunk: torch.Tensor, state: StackState
    ) -> tuple[torch.Tensor, StackState]:
        """Run [batch, channels, frames] through the stack."""
        # Same order as ConvNeXtStack.forward(), trainer lines 761 to 777.
        x, embed_state = self.embed.step(chunk, state.embed)
        x = self.stack.norm(x.transpose(1, 2)).transpose(1, 2)
        x, block_states = self.blocks.step(x, state.blocks)
        x = self.stack.final_layer_norm(x.transpose(1, 2)).transpose(1, 2)
        return x, StackState(embed=embed_state, blocks=block_states)
