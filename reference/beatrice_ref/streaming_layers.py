"""Streaming versions of the trainer's layers.

Each layer holds only fixed weights. Its memory is a separate, named state that goes
into `step()` and comes back out, so nothing is hidden and two streams never mix.

A layer with lookahead runs late, so its first outputs are warm-up, not real frames.
The offline code has silence there. So each layer is told how many warm-up frames
will reach it, and it replaces them with silence before it remembers them.
"""

from typing import Any, NamedTuple

import torch

from beatrice_ref import pitch
from beatrice_ref.upstream import load_trainer

# How far back the phone extractor's attention looks: 8 seconds (decision D30).
HISTORY_FRAMES = 800

FRAME_SAMPLES = 160  # Input samples in one 10 ms frame, at 16 kHz.

# Silent samples to put before the audio, so chunks end where frames become ready
# (decision D32).
GRID_SHIFT = 120

# A stream starts as if this many silent frames came before the audio (decision D40).
# The trainer fills the start of its pitch track with a mirror copy of frame 2, which
# needs 5.25 frames of audio. With 6 silent frames, it only copies silence.
SILENT_START_FRAMES = 6


def prepared_weight(layer: Any) -> torch.Tensor:
    """Return a layer's final weights, worked out once before the stream starts.

    The trainer works them out again on every call, with the same result. In 10 ms
    chunks, that took about half of the whole model's time (decision D49).
    """
    trainer = load_trainer()
    if isinstance(layer, (trainer.WSConv1d, trainer.WSLinear)):
        return layer.standardized_weight()
    return layer.weight


class FixedLinear:
    """The trainer's `nn.Linear` or `WSLinear`, with its weights prepared once."""

    def __init__(self, linear: Any) -> None:
        self.weight = prepared_weight(linear)
        self.bias = linear.bias

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


class FixedPointwiseConv:
    """A `WSConv1d` that looks at one frame at a time, with its weights prepared once.

    It needs no past frames, so it has no state.
    """

    def __init__(self, conv: Any) -> None:
        assert conv.kernel_size == (1,)
        self.weight = prepared_weight(conv)
        self.bias = conv.bias

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.conv1d(x, self.weight, self.bias)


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
        self.weight = prepared_weight(conv)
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


class AttentionState(NamedTuple):
    """What self-attention remembers between chunks.

    keys, values: [batch, heads, past frames, channels per head], the newest frames.
    """

    keys: torch.Tensor  # What each past frame can be matched by.
    values: torch.Tensor  # What each past frame contributes.
    next_frame: int  # The number of the next input frame. Below 0 is warm-up.


class StreamingAttention:
    """The phone extractor's self-attention, streaming.

    A frame looks at itself and at every 4th frame before it. The trainer does this
    by sorting frames into 4 groups. It comes to the same thing, because there is no
    position information: only the distance between two frames decides.

    history_frames: how many of the newest frames it may look at. Must be a multiple
        of 4. The current frame counts as one of them.
    """

    GROUPS = 4

    def __init__(self, attention: Any, history_frames: int) -> None:
        if history_frames <= 0 or history_frames % self.GROUPS != 0:
            raise ValueError(
                f"history must be a positive multiple of 4, got {history_frames}"
            )
        self.attention = attention
        self.heads = attention.num_heads
        self.head_channels = attention.head_dim
        self.lookahead = 0
        # The oldest frame it can reach, counted back from the current one.
        self.past_frames = history_frames - self.GROUPS
        self.distances = torch.arange(self.past_frames, -1, -self.GROUPS)

    def initial_state(self, batch_size: int, warm_up: int = 0) -> AttentionState:
        """Return the state for a new stream. `warm_up` is the lookahead before it."""
        shape = (batch_size, self.heads, self.past_frames, self.head_channels)
        empty = self.attention.in_proj_weight.new_zeros(shape)
        return AttentionState(keys=empty, values=empty, next_frame=-warm_up)

    def step(
        self, chunk: torch.Tensor, state: AttentionState
    ) -> tuple[torch.Tensor, AttentionState]:
        """Attend for each frame of [batch, channels, frames]."""
        attention = self.attention
        batch_size, _, count = chunk.shape
        projected = torch.nn.functional.linear(
            chunk.transpose(1, 2), attention.in_proj_weight, attention.in_proj_bias
        )
        projected = projected.view(batch_size, count, 3, self.heads, self.head_channels)
        # Three of [batch, heads, frames, channels per head].
        queries, new_keys, new_values = projected.permute(2, 0, 3, 1, 4)
        keys = torch.cat([state.keys, new_keys], dim=2)
        values = torch.cat([state.values, new_values], dim=2)

        # For each frame, the places in `keys` it looks at: [frames, looked at].
        current = torch.arange(count)[:, None] + self.past_frames
        places = current - self.distances
        # Places before frame 0 hold nothing yet, so they are skipped, not treated as
        # silence. Every frame may see itself. Otherwise a warm-up frame would see
        # nothing, and a plain softmax over nothing gives NaN (not a number).
        frame_numbers = places + state.next_frame - self.past_frames
        visible = (frame_numbers >= 0) | (self.distances == 0)

        # One small attention per frame: 1 query against the frames it looks at.
        attended = torch.nn.functional.scaled_dot_product_attention(
            queries[:, :, :, None],
            keys[:, :, places],
            values[:, :, places],
            attn_mask=visible[:, None],
        )
        attended = attended[:, :, :, 0].permute(0, 2, 1, 3).flatten(2)
        output = attention.out_proj(attended).transpose(1, 2)

        new_state = AttentionState(
            keys=keys[:, :, count:],
            values=values[:, :, count:],
            next_frame=state.next_frame + count,
        )
        return output, new_state


class BlockState(NamedTuple):
    """What a ConvNeXt block remembers between chunks."""

    conv: ConvState
    attention: AttentionState | None  # Only for blocks with self-attention.


class StreamingBlock:
    """A streaming `ConvNeXtBlock`, with or without attention.

    history_frames: how far back self-attention looks.
    voice: [1, entries, channels], the target voice's table for cross-attention. It
        never changes during a stream, so cross-attention needs no state.
    """

    def __init__(
        self, block: Any, history_frames: int, voice: torch.Tensor | None
    ) -> None:
        self.block = block
        self.conv = StreamingConv(block.dwconv)
        self.widen = FixedLinear(block.pwconv1)
        self.narrow = FixedLinear(block.pwconv2)
        self.lookahead = self.conv.lookahead
        self.voice = voice
        self.self_attention = None
        if block.cross_attention and voice is None:
            raise ValueError("a block with cross-attention needs a voice")
        if block.use_mha and not block.cross_attention:
            self.self_attention = StreamingAttention(block.mha, history_frames)

    def initial_state(self, batch_size: int, warm_up: int = 0) -> BlockState:
        """Return the state for a new stream. `warm_up` is the lookahead before it."""
        attention_state = None
        if self.self_attention:
            attention_state = self.self_attention.initial_state(batch_size, warm_up)
        return BlockState(
            conv=self.conv.initial_state(batch_size, warm_up),
            attention=attention_state,
        )

    def step(
        self, chunk: torch.Tensor, state: BlockState
    ) -> tuple[torch.Tensor, BlockState]:
        """Run [batch, channels, frames] through the block."""
        block = self.block
        # Same order as ConvNeXtBlock.forward(), trainer lines 602 to 627.
        attention_state = None
        if block.use_mha:
            x = block.attn_norm(chunk.transpose(1, 2))
            if self.self_attention:
                x, attention_state = self.self_attention.step(
                    x.transpose(1, 2), state.attention
                )
            else:
                voice = self.voice.expand(len(chunk), -1, -1)
                x = block.mha(x, voice).transpose(1, 2)
            chunk = x + chunk

        # Same order as ConvNeXtBlock.forward(), trainer lines 629 to 643.
        x = chunk
        if block.enable_scaling:
            x = x * block.pre_scale
        x, conv_state = self.conv.step(x, state.conv)
        x = x.transpose(1, 2)
        x = block.norm(x)
        x = self.widen(x)
        x = torch.nn.functional.gelu(x, approximate="tanh")
        x = self.narrow(x)
        if not block.use_weight_standardization:
            x = x * block.gamma
        if block.enable_scaling:
            x = x * (block.post_scale * block.post_scale_weight)
        x = x.transpose(1, 2)
        # The convolution has no lookahead, so `x` and `chunk` hold the same frames.
        return x + chunk, BlockState(conv=conv_state, attention=attention_state)


class StackState(NamedTuple):
    """What a ConvNeXt stack remembers between chunks."""

    embed: ConvState  # For the convolution at the input.
    blocks: tuple[BlockState, ...]  # One for each block, in order.


class StreamingStack:
    """A streaming `ConvNeXtStack`.

    history_frames: how far back self-attention looks, if the stack has it.
    voice: the target voice's table for cross-attention, if the stack has it.
    lookahead: the total of the input convolution and every block.
    """

    def __init__(
        self,
        stack: Any,
        history_frames: int = HISTORY_FRAMES,
        voice: torch.Tensor | None = None,
    ) -> None:
        self.stack = stack
        self.embed = StreamingConv(stack.embed)
        self.blocks = StreamingChain(
            [StreamingBlock(block, history_frames, voice) for block in stack.convnext]
        )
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


class StreamingFrontEnd:
    """The phone extractor's first part, streaming: 160 samples in, 1 frame out.

    Each frame needs 240 samples: 40 before it, its own 160, and 40 after it. So a
    frame is ready 40 samples after it ends.

    Waiting for the whole next frame would waste 120 samples. Instead, the caller
    puts `GRID_SHIFT` silent samples before the audio. Then each chunk ends exactly
    where a frame becomes ready. The first output is that silence, so it is warm-up.

    lookahead: 1 frame, because of that warm-up.
    lookahead_samples: the future audio a frame really needs.
    """

    # The state is the newest 80 samples: 40 before the next frame, and its first 40.
    PAST_SAMPLES = 80

    def __init__(self, feature_extractor: Any) -> None:
        self.feature_extractor = feature_extractor
        self.lookahead = 1
        self.lookahead_samples = FRAME_SAMPLES - GRID_SHIFT

    def initial_state(self, batch_size: int) -> torch.Tensor:
        """Return the state for a new stream: [batch, 1, samples] of silence."""
        weight = next(self.feature_extractor.parameters())
        return weight.new_zeros(batch_size, 1, self.PAST_SAMPLES)

    def step(
        self, chunk: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn [batch, 1, samples] into [batch, channels, frames].

        The number of samples must be a multiple of 160.
        """
        if chunk.size(2) % FRAME_SAMPLES != 0:
            raise ValueError(f"need whole frames of 160 samples, got {chunk.size(2)}")
        samples = torch.cat([state, chunk], dim=2)
        # Same order as FeatureExtractor.forward(), trainer lines 837 to 842. Its
        # padding of 40 samples on each side is left out, because we have real ones.
        x = samples
        front_end = self.feature_extractor
        for conv in (
            front_end.conv0,
            front_end.conv1,
            front_end.conv2,
            front_end.conv3,
            front_end.conv4,
            front_end.conv5,
        ):
            x = torch.nn.functional.gelu(conv(x), approximate="tanh")
        return x, samples[:, :, -self.PAST_SAMPLES :]


class PhoneState(NamedTuple):
    """What the phone extractor remembers between chunks."""

    samples: torch.Tensor  # [batch, 1, 80], the newest input samples.
    backbone: StackState


class StreamingPhoneExtractor:
    """A streaming `PhoneExtractor`: 160 samples in, 1 frame of phone features out.

    The caller puts `GRID_SHIFT` silent samples before the audio.

    The codebook is attached to the trainer's `head`, so it runs here too once the
    converter's target speaker is set. It looks at one frame at a time, so it needs
    no state.

    lookahead, lookahead_samples: as in `StreamingFrontEnd`.
    """

    def __init__(
        self, phone_extractor: Any, history_frames: int = HISTORY_FRAMES
    ) -> None:
        self.phone_extractor = phone_extractor
        self.front_end = StreamingFrontEnd(phone_extractor.feature_extractor)
        self.backbone = StreamingStack(phone_extractor.backbone, history_frames)
        self.lookahead = self.front_end.lookahead + self.backbone.lookahead
        self.lookahead_samples = self.front_end.lookahead_samples

    def initial_state(self, batch_size: int) -> PhoneState:
        """Return the state for a new stream."""
        return PhoneState(
            samples=self.front_end.initial_state(batch_size),
            backbone=self.backbone.initial_state(batch_size, self.front_end.lookahead),
        )

    def step(
        self, chunk: torch.Tensor, state: PhoneState
    ) -> tuple[torch.Tensor, PhoneState]:
        """Turn [batch, 1, samples] into [batch, channels, frames]."""
        # Same order as PhoneExtractor.forward(), trainer lines 915 to 923.
        x, samples = self.front_end.step(chunk, state.samples)
        x = self.phone_extractor.feature_projection(x)
        x, backbone = self.backbone.step(x, state.backbone)
        x = self.phone_extractor.head(torch.nn.functional.gelu(x, approximate="tanh"))
        return x, PhoneState(samples=samples, backbone=backbone)


class PitchFeatureState(NamedTuple):
    """What the pitch features remember between chunks."""

    samples: torch.Tensor  # [batch, 400], the newest input samples.
    spectrum: torch.Tensor  # [batch, 64, 1], complex: the newest frame's spectrum.
    warm_up_left: int  # How many of the next frames start before the audio.


class StreamingPitchFeatures:
    """The trainer's `extract_pitch_features`, streaming.

    Each frame needs 200 samples before it and 200 after it. The caller puts
    `GRID_SHIFT` silent samples before the audio, as for the phone extractor.

    lookahead: 2 frames. Output 0 is silence, and output 1 is the frame before frame 0.
    lookahead_samples: the future audio a frame really needs.
    """

    def __init__(self, dtype: torch.dtype) -> None:
        self.dtype = dtype
        self.lookahead = 2
        self.lookahead_samples = self.lookahead * FRAME_SAMPLES - GRID_SHIFT

    def initial_state(self, batch_size: int) -> PitchFeatureState:
        """Return the state for a new stream."""
        return PitchFeatureState(
            samples=torch.zeros(
                batch_size, pitch.WINDOW - pitch.FRAME_SAMPLES, dtype=self.dtype
            ),
            spectrum=torch.zeros(
                batch_size, pitch.BINS, 1, dtype=self.dtype.to_complex()
            ),
            warm_up_left=self.lookahead,
        )

    def step(
        self, chunk: torch.Tensor, state: PitchFeatureState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, PitchFeatureState]:
        """Turn [batch, 1, samples] into frequencies, repeats, and energy.

        `pitch.extract_pitch_features` describes the three outputs.
        """
        if chunk.size(2) % FRAME_SAMPLES != 0:
            raise ValueError(f"need whole frames of 160 samples, got {chunk.size(2)}")
        samples = torch.cat([state.samples, chunk[:, 0]], dim=1)
        # The window of the frame before frame 0 already holds real audio. Offline,
        # frame 0 sees nothing before it, so the warm-up frames must be forgotten.
        warm_up = min(state.warm_up_left, chunk.size(2) // FRAME_SAMPLES)
        frequencies, repeats, energy, spectrum = pitch.extract_pitch_features(
            samples, state.spectrum, warm_up
        )
        new_state = PitchFeatureState(
            samples=samples[:, -state.samples.size(1) :],
            spectrum=spectrum,
            warm_up_left=state.warm_up_left - warm_up,
        )
        return frequencies, repeats, energy, new_state


class PitchState(NamedTuple):
    """What the pitch estimator remembers between chunks."""

    features: PitchFeatureState
    backbone: StackState


class StreamingPitchEstimator:
    """A streaming `PitchEstimator`: 160 samples in, 1 frame of scores and energy out.

    The caller puts `GRID_SHIFT` silent samples before the audio. Picking a pitch
    from the scores looks at one frame at a time, so it needs no state. Use the
    trainer's `sample_pitch` for that.

    The two outputs run late by different amounts, because only the scores go
    through the backbone.

    lookahead, lookahead_samples: for the pitch scores.
    energy_lookahead, energy_lookahead_samples: for the energy.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator
        self.features = StreamingPitchFeatures(estimator.head.weight.dtype)
        self.backbone = StreamingStack(estimator.backbone)
        self.energy_lookahead = self.features.lookahead
        self.energy_lookahead_samples = self.features.lookahead_samples
        self.lookahead = self.features.lookahead + self.backbone.lookahead
        self.lookahead_samples = (
            self.features.lookahead_samples + self.backbone.lookahead * FRAME_SAMPLES
        )

    def initial_state(self, batch_size: int) -> PitchState:
        """Return the state for a new stream."""
        return PitchState(
            features=self.features.initial_state(batch_size),
            backbone=self.backbone.initial_state(batch_size, self.features.lookahead),
        )

    def step(
        self, chunk: torch.Tensor, state: PitchState
    ) -> tuple[torch.Tensor, torch.Tensor, PitchState]:
        """Turn [batch, 1, samples] into pitch scores and energy.

        The scores are [batch, pitches, frames]. The energy is [batch, 1, frames].
        """
        estimator = self.estimator
        frequencies, repeats, energy, features = self.features.step(
            chunk, state.features
        )
        # Same order as PitchEstimator.forward(), trainer lines 1290 to 1300.
        x = torch.nn.functional.gelu(
            estimator.instfreq_embed_0(frequencies), approximate="tanh"
        )
        x = estimator.instfreq_embed_1(x)
        y = torch.nn.functional.gelu(estimator.corr_embed_0(repeats), approximate="tanh")
        y = estimator.corr_embed_1(y)
        x = torch.nn.functional.gelu(x + y, approximate="tanh")
        x, backbone = self.backbone.step(x, state.backbone)
        return estimator.head(x), energy, PitchState(features, backbone)
