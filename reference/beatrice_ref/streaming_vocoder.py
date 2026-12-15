"""The last part of the model, streaming: joined features in, 24 kHz audio out.

For each frame the vocoder makes three things from the features:

- a pulse shape. One pulse goes at every pitch mark, where a new pitch cycle starts.
- the noise levels, for the breathy part of the voice.
- a final filter, which shapes the pulses and the noise together.

Pulses, noise, and filtered sound all ring on into later frames. So the state keeps
the unfinished end of each one, and the next chunk adds to it.
"""

import math
from typing import Any, NamedTuple

import torch
from dareda.noise import excitation, starting_phase

from beatrice_ref.streaming_layers import FixedPointwiseConv, StackState, StreamingStack
from beatrice_ref.vocoder import make_pulses

OUTPUT_FRAME_SAMPLES = 240  # Output samples in one 10 ms frame, at 24 kHz.
SAMPLE_RATE = 24000.0
PULSE_LENGTH = 512  # Also the length of the final filter.
FILTER_SPACE = 768  # Room for one frame and the ringing of its filter.

# The trainer drops this many samples at the start, so its output can move earlier.
# A stream can't hear the future, so here they become delay.
TRAINER_OFFSET = 120

# One more sample of delay, to find a pitch mark on the last sample of a frame. Only
# the pitch of the next frame tells if it is there (decision D44).
HELD_BACK = 1


class VocoderState(NamedTuple):
    """What the vocoder remembers between chunks."""

    prenet: StackState
    pulse_stack: StackState
    noise_stack: StackState
    filter_stack: StackState
    next_frame: int  # The number of the next frame. Below 0 is warm-up.
    phase: torch.Tensor  # [batch], float64. The pitch cycle at the newest sample.
    # The spectrum of the newest frame's pulse: [batch, 257, 1].
    pulse_amp: torch.Tensor
    pulse_phase: torch.Tensor
    noise_tail: torch.Tensor  # [batch, 240], the faded-out half of the last window.
    # [batch, 512], pulses and noise before the final filter. Place 0 is the newest
    # sample, which is held back. The rest is the ringing of earlier pulses.
    sound_tail: torch.Tensor
    last_filter: torch.Tensor  # [batch, 512], for the sample that is held back.
    filtered_tail: torch.Tensor  # [batch, 528], the ringing of the final filter.


class StreamingVocoder:
    """The trainer's `Vocoder`, streaming.

    speaker, seed: fixed for the whole stream.
    lookahead: how many future frames of features an output needs. The pitch must
        come this many frames later than the features, as `StreamingJoin` does.
    delay_samples: how late the output is, counted in output samples from the
        features. It includes the lookahead, and it never changes.
    """

    def __init__(self, converter: Any, speaker: int, seed: int) -> None:
        self.vocoder = converter.vocoder
        self.seed = seed
        # The speaker's own table, for the cross-attention: [1, entries, channels].
        voice = converter.key_value_speaker_embedding.weight[speaker].view(
            1,
            converter.key_value_speaker_embedding_length,
            converter.key_value_speaker_embedding_channels,
        )
        self.prenet = StreamingStack(self.vocoder.prenet, voice=voice)
        self.pulse_stack = StreamingStack(self.vocoder.ir_generator)
        self.noise_stack = StreamingStack(self.vocoder.aperiodicity_generator)
        self.filter_stack = StreamingStack(self.vocoder.post_filter_generator)
        self.pulse_post = FixedPointwiseConv(self.vocoder.ir_generator_post)
        self.noise_post = FixedPointwiseConv(self.vocoder.aperiodicity_generator_post)
        self.filter_post = FixedPointwiseConv(self.vocoder.post_filter_generator_post)
        self.lookahead = self.prenet.lookahead
        self.delay_samples = (
            self.lookahead * OUTPUT_FRAME_SAMPLES + TRAINER_OFFSET + HELD_BACK
        )

    def initial_state(self, batch_size: int, warm_up: int = 0) -> VocoderState:
        """Return the state for a new stream. `warm_up` is the lookahead before it."""
        weight = self.vocoder.ir_window

        def empty(*shape: int) -> torch.Tensor:
            return weight.new_zeros(batch_size, *shape)

        return VocoderState(
            prenet=self.prenet.initial_state(batch_size, warm_up),
            pulse_stack=self.pulse_stack.initial_state(batch_size),
            noise_stack=self.noise_stack.initial_state(batch_size),
            filter_stack=self.filter_stack.initial_state(batch_size),
            next_frame=-(warm_up + self.lookahead),
            phase=torch.zeros(batch_size, dtype=torch.float64),
            pulse_amp=empty(PULSE_LENGTH // 2 + 1, 1),
            pulse_phase=empty(PULSE_LENGTH // 2 + 1, 1),
            noise_tail=empty(OUTPUT_FRAME_SAMPLES),
            sound_tail=empty(PULSE_LENGTH),
            last_filter=empty(PULSE_LENGTH),
            filtered_tail=empty(FILTER_SPACE - OUTPUT_FRAME_SAMPLES),
        )

    def step(
        self, features: torch.Tensor, pitch: torch.Tensor, state: VocoderState
    ) -> tuple[torch.Tensor, VocoderState]:
        """Turn one chunk into audio.

        features: [batch, channels, frames].
        pitch: [batch, frames], in Hz. Always float32, as in the trainer.
        Returns [batch, 240 * frames]. It is silent during the warm-up.
        """
        batch_size, _, frames = features.shape
        x, prenet = self.prenet.step(features, state.prenet)
        state = state._replace(prenet=prenet, next_frame=state.next_frame + frames)

        # Leave the warm-up out completely, so the parts below start with frame 0.
        warm_up = min(max(frames - state.next_frame, 0), frames)
        silence = features.new_zeros(batch_size, warm_up * OUTPUT_FRAME_SAMPLES)
        if warm_up == frames:
            return silence, state
        x, pitch = x[:, :, warm_up:], pitch[:, warm_up:]

        noise, state = self._noise(x, state)
        sound, state = self._add_pulses(x, pitch, noise, state)
        audio, state = self._filter(x, sound, state)
        return torch.cat([silence, audio], dim=1), state

    def _noise(
        self, x: torch.Tensor, state: VocoderState
    ) -> tuple[torch.Tensor, VocoderState]:
        """Return the breathy noise of each frame: [batch, 240 * frames]."""
        vocoder = self.vocoder
        levels, noise_stack = self.noise_stack.step(x, state.noise_stack)
        levels = self.noise_post(torch.nn.functional.silu(levels))
        levels = levels * vocoder.aperiodicity_scale

        # Same order as generate_noise(), trainer lines 1466 to 1491. Each window
        # covers two hops, so it reaches into the next frame.
        frames = x.size(2)
        first_frame = state.next_frame - frames
        raw = torch.from_numpy(excitation(self.seed, first_frame, frames)).to(x.dtype)
        raw_windows = raw.unfold(0, 2 * OUTPUT_FRAME_SAMPLES, OUTPUT_FRAME_SAMPLES)
        spectrum = torch.fft.rfft(raw_windows, dim=1)
        # The trainer drops the lowest frequency, and scales each of the others.
        shaped = torch.nn.functional.pad(
            spectrum[:, 1:] * levels.transpose(1, 2), (1, 0)
        )
        windows = torch.fft.irfft(shaped, n=2 * OUTPUT_FRAME_SAMPLES, dim=2)
        windows = windows * torch.hann_window(2 * OUTPUT_FRAME_SAMPLES, dtype=x.dtype)

        # Each frame is its own window fading in, plus the one before fading out.
        fade_in, fade_out = windows.split(OUTPUT_FRAME_SAMPLES, dim=2)
        before = torch.cat([state.noise_tail[:, None], fade_out[:, :-1]], dim=1)
        state = state._replace(noise_stack=noise_stack, noise_tail=fade_out[:, -1])
        return (fade_in + before).flatten(1), state

    def _add_pulses(
        self,
        x: torch.Tensor,
        pitch: torch.Tensor,
        noise: torch.Tensor,
        state: VocoderState,
    ) -> tuple[torch.Tensor, VocoderState]:
        """Add a pulse to the noise at every pitch mark.

        Returns [batch, 240 * frames], 1 sample late: it starts with the sample that
        the last chunk held back, and holds back its own last one.
        """
        vocoder = self.vocoder
        batch_size, _, frames = x.shape
        samples = frames * OUTPUT_FRAME_SAMPLES

        # Same order as Vocoder.forward(), trainer lines 1962 to 1969.
        shapes, pulse_stack = self.pulse_stack.step(x, state.pulse_stack)
        shapes = self.pulse_post(torch.nn.functional.silu(shapes))
        shapes = shapes * vocoder.ir_scale
        bins = PULSE_LENGTH // 2 + 1
        amp = shapes[:, :bins].exp()
        phase_shift = torch.nn.functional.pad(shapes[:, bins:], (0, 0, 1, 1))
        phase_shift[:, 1::2] += math.pi

        # The phase counts pitch cycles. It climbs from 0 to 1, then wraps to 0.
        per_sample = pitch.repeat_interleave(OUTPUT_FRAME_SAMPLES, dim=1)
        cycles = (per_sample / SAMPLE_RATE).double()
        if state.next_frame == frames:  # These are the first real frames.
            cycles[:, 0] = starting_phase(self.seed)
        # Place 0 is the last sample of the chunk before.
        exact_phase = torch.cat([state.phase[:, None], cycles], dim=1).cumsum(1) % 1.0
        phase = exact_phase.to(x.dtype)

        # A pitch mark is where the phase wraps, so the next value is lower.
        voice, sample = torch.nonzero(phase[:, :-1] > phase[:, 1:], as_tuple=True)
        # A mark at place 0 belongs to the frame before, so it has that pulse shape.
        frame = (sample + OUTPUT_FRAME_SAMPLES - 1) // OUTPUT_FRAME_SAMPLES
        amp = torch.cat([state.pulse_amp, amp], dim=2)
        phase_shift = torch.cat([state.pulse_phase, phase_shift], dim=2)
        pulses = make_pulses(
            amp[voice, :, frame],
            phase_shift[voice, :, frame],
            vocoder.ir_window,
            phase[voice, sample],
            phase[voice, sample + 1],
        )

        # Here too, place 0 is the last sample of the chunk before.
        sound = x.new_zeros(batch_size, samples + PULSE_LENGTH)
        sound[:, :PULSE_LENGTH] += state.sound_tail
        sound[:, 1 : samples + 1] += noise
        places = sample[:, None] + torch.arange(PULSE_LENGTH)
        voices = voice[:, None].expand(-1, PULSE_LENGTH)
        sound.index_put_((voices, places), pulses, accumulate=True)

        state = state._replace(
            pulse_stack=pulse_stack,
            phase=exact_phase[:, -1],
            pulse_amp=amp[:, :, -1:],
            pulse_phase=phase_shift[:, :, -1:],
            sound_tail=sound[:, samples:],
        )
        return sound[:, :samples], state

    def _filter(
        self, x: torch.Tensor, sound: torch.Tensor, state: VocoderState
    ) -> tuple[torch.Tensor, VocoderState]:
        """Shape the sound with each frame's own filter: [batch, 240 * frames]."""
        vocoder = self.vocoder
        batch_size, _, frames = x.shape
        filters, filter_stack = self.filter_stack.step(x, state.filter_stack)
        filters = self.filter_post(torch.nn.functional.silu(filters))
        filters = filters * vocoder.post_filter_scale
        filters[:, 0] += 1.0
        filters = filters.transpose(1, 2)  # [batch, frames, 512]

        # The sound is 1 sample late. So in each piece of 240, the first sample still
        # belongs to the frame before, and needs that frame's filter.
        pieces = sound.reshape(batch_size, frames, OUTPUT_FRAME_SAMPLES).clone()
        held_back = pieces[:, :, :1].clone()
        pieces[:, :, 0] = 0
        ringing = torch.fft.irfft(
            torch.fft.rfft(pieces, n=FILTER_SPACE)
            * torch.fft.rfft(filters, n=FILTER_SPACE),
            n=FILTER_SPACE,
        )
        before = torch.cat([state.last_filter[:, None], filters[:, :-1]], dim=1)
        ringing[:, :, :PULSE_LENGTH] += held_back * before

        # Add the pieces together, each one 240 samples after the one before.
        length = (frames - 1) * OUTPUT_FRAME_SAMPLES + FILTER_SPACE
        audio = x.new_zeros(batch_size, length)
        audio[:, : FILTER_SPACE - OUTPUT_FRAME_SAMPLES] += state.filtered_tail
        for frame in range(frames):
            start = frame * OUTPUT_FRAME_SAMPLES
            audio[:, start : start + FILTER_SPACE] += ringing[:, frame]

        state = state._replace(
            filter_stack=filter_stack,
            last_filter=filters[:, -1],
            filtered_tail=audio[:, frames * OUTPUT_FRAME_SAMPLES :],
        )
        return audio[:, : frames * OUTPUT_FRAME_SAMPLES], state
