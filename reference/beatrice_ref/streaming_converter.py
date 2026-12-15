"""The whole model, streaming: 16 kHz samples in, 24 kHz samples out.

The model works on frames of 160 samples, and needs 40 samples from after a frame. So
the frames here start 40 samples before the chunks. Then each chunk ends with exactly
the last sample a frame needs, and nothing waits for the next chunk (decision D47).

Offline gives the same output when 40 silent samples come before the audio.
"""

import math
from typing import Any, NamedTuple

import numpy as np
import torch

from beatrice_ref.convert import repeatable_math
from beatrice_ref.streaming_join import JoinState, StreamingJoin
from beatrice_ref.streaming_layers import FRAME_SAMPLES, HISTORY_FRAMES
from beatrice_ref.streaming_vocoder import (
    OUTPUT_FRAME_SAMPLES,
    StreamingVocoder,
    VocoderState,
)


class ConverterState(NamedTuple):
    """What the whole model remembers between chunks."""

    join: JoinState
    vocoder: VocoderState


class StreamingConverter:
    """Turns 16 kHz speech into 24 kHz speech in another voice, chunk by chunk.

    speaker, seed, pitch_shift, formant_shift: fixed for the whole stream.
        `convert()` describes the last three.
    delay_samples: how late the output is, counted in output samples. Input sample N
        is heard at output sample 1.5 * N + delay_samples. It never changes.
        The wait for a whole chunk of input comes on top of it.
    flush_samples: how much silence to send after the last audio. When the input
        stops, the end of the sound is still inside. This many silent input samples
        (480, or 30 ms) push it out. It is the delay, rounded up to whole frames.
    """

    def __init__(
        self,
        converter: Any,
        speaker: int = 0,
        seed: int = 0,
        pitch_shift: float = 0.0,
        formant_shift: float = 0.0,
        history_frames: int = HISTORY_FRAMES,
    ) -> None:
        self.join = StreamingJoin(
            converter, speaker, pitch_shift, formant_shift, history_frames
        )
        self.vocoder = StreamingVocoder(converter, speaker, seed)
        # The features come a little after the end of their frame. That wait is
        # counted in input samples, and 160 of those last as long as 240 outputs.
        features_late = (
            self.join.lookahead_samples * OUTPUT_FRAME_SAMPLES // FRAME_SAMPLES
        )
        self.delay_samples = features_late + self.vocoder.delay_samples
        flush_frames = math.ceil(self.delay_samples / OUTPUT_FRAME_SAMPLES)
        self.flush_samples = flush_frames * FRAME_SAMPLES

    def start(self, batch_size: int = 1) -> ConverterState:
        """Begin a new stream, as if 60 ms of silence came first.

        That silence runs here, before any audio arrives, so it adds no delay.
        """
        joined, join_state = self.join.start(batch_size)
        vocoder_state = self.vocoder.initial_state(batch_size, self.join.lookahead)
        # The sound of that silence is not part of the output.
        _, vocoder_state = self.vocoder.step(
            joined.features, joined.pitch, vocoder_state
        )
        state = ConverterState(join_state, vocoder_state)
        # One more silent chunk. The parts ask for 120 silent samples before the audio
        # (`GRID_SHIFT`). The other 40 are the early start of the frames.
        silence = joined.features.new_zeros(batch_size, 1, FRAME_SAMPLES)
        _, state = self.step(silence, state)
        return state

    def step(
        self, chunk: torch.Tensor, state: ConverterState
    ) -> tuple[torch.Tensor, ConverterState]:
        """Turn [batch, 1, 160 * frames] into [batch, 240 * frames].

        The number of samples must be a multiple of 160.
        """
        joined, join_state = self.join.step(chunk, state.join)
        output, vocoder_state = self.vocoder.step(
            joined.features, joined.pitch, state.vocoder
        )
        return output, ConverterState(join_state, vocoder_state)


def stream_clip(
    converter: Any,
    audio: np.ndarray,
    speaker: int = 0,
    seed: int = 0,
    pitch_shift: float = 0.0,
    formant_shift: float = 0.0,
    history_frames: int = HISTORY_FRAMES,
) -> np.ndarray:
    """Convert one whole clip by streaming it in 10 ms chunks.

    audio: float32 samples at 16 kHz, shape [samples].
    The other settings are the same as for `StreamingConverter`.
    Returns float32 samples at 24 kHz that line up with the input: the delay is cut
    off. The silence that pushes the end out is added here, so nothing is missing.
    """
    layer = StreamingConverter(
        converter, speaker, seed, pitch_shift, formant_shift, history_frames
    )
    # Fill up the last frame, then add the silence that pushes everything out.
    silence = -len(audio) % FRAME_SAMPLES + layer.flush_samples
    samples = torch.from_numpy(np.pad(audio, (0, silence)))[None, None]
    outputs = []
    with torch.inference_mode(), repeatable_math():
        state = layer.start()
        for chunk in samples.split(FRAME_SAMPLES, dim=2):
            output, state = layer.step(chunk, state)
            outputs.append(output)
    converted = torch.cat(outputs, dim=1)[0, layer.delay_samples :]
    return converted[: len(audio) * OUTPUT_FRAME_SAMPLES // FRAME_SAMPLES].numpy()
