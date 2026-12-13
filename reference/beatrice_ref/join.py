"""Join the features of each frame into one input for the vocoder, streaming.

Five things are added together for each frame: the phone features, the pitch, four
pitch features (the energy is one of them), the speaker, and the formant shift.

The parts run late by different amounts, and that is exactly what the trainer wants.
When phone frame F is ready, energy frame F-1 and pitch frame F-2 are ready too, and
the trainer joins those three. So nothing has to be remembered to line them up.
"""

from typing import Any, NamedTuple

import torch

from beatrice_ref.convert import check_formant_shift
from beatrice_ref.streaming import (
    FRAME_SAMPLES,
    HISTORY_FRAMES,
    SILENT_START_FRAMES,
    PhoneState,
    PitchState,
    StreamingPhoneExtractor,
    StreamingPitchEstimator,
)

LOWEST_PITCH = 55.0  # What pitch number 0 stands for, in Hz.


class JoinedFeatures(NamedTuple):
    """What the vocoder needs. The two parts run late by different amounts."""

    features: torch.Tensor  # [batch, channels, frames]
    pitch: torch.Tensor  # [batch, frames], in Hz, with the pitch shift added.


class JoinState(NamedTuple):
    """What the joined features remember between chunks."""

    phone: PhoneState
    pitch: PitchState


class StreamingJoin:
    """Audio samples in, joined features out: 160 samples for each frame.

    The caller puts `GRID_SHIFT` silent samples before the audio.

    speaker, pitch_shift, formant_shift: fixed for the whole stream. `convert()`
        describes the two shifts.
    lookahead, lookahead_samples: for the features.
    pitch_lookahead: for the pitch. The vocoder uses it 2 frames later than the
        features, so waiting for it adds no delay.
    """

    def __init__(
        self,
        converter: Any,
        speaker: int,
        pitch_shift: float = 0.0,
        formant_shift: float = 0.0,
        history_frames: int = HISTORY_FRAMES,
    ) -> None:
        check_formant_shift(formant_shift)
        self.converter = converter
        self.speaker = speaker
        self.estimator = converter.frozen_modules["pitch_estimator"]
        self.phone = StreamingPhoneExtractor(
            converter.frozen_modules["phone_extractor"], history_frames
        )
        self.pitch = StreamingPitchEstimator(self.estimator)
        self.lookahead = self.phone.lookahead
        self.lookahead_samples = self.phone.lookahead_samples
        self.pitch_lookahead = self.pitch.lookahead

        # The pitch is a number from 1 to 447, with 8 steps to a semitone.
        steps_per_semitone = self.estimator.pitch_bins_per_octave / 12
        self.pitch_steps = round(pitch_shift * steps_per_semitone)
        # The model knows the formant shifts -2, -1.5, and so on, as 0, 1, and so on.
        formant_number = round((formant_shift + 2) * 2)
        # These two never change during a stream: [1, channels, 1].
        self.voice = (
            converter.embed_speaker.weight[speaker]
            + converter.embed_formant_shift.weight[formant_number]
        )[None, :, None]

    def start(self, batch_size: int) -> tuple[JoinedFeatures, JoinState]:
        """Begin a new stream, as if 60 ms of silence came first.

        Returns the frames for that silence, which the vocoder needs first, and the
        state. All of it is known before any audio arrives, so it adds no delay.
        """
        state = JoinState(
            phone=self.phone.initial_state(batch_size),
            pitch=self.pitch.initial_state(batch_size),
        )
        silence = self.voice.new_zeros(
            batch_size, 1, SILENT_START_FRAMES * FRAME_SAMPLES
        )
        phone, energy, pitch, pitch_features, state = self._hear(silence, state)

        # At the very start, the trainer has no earlier pitch. It copies later frames,
        # like a mirror: frame 0 uses pitch 2, and frame 1 uses pitch 1. Here, phone
        # frame F is at place F + 1, and pitch frame F is at place F + 3. The trainer
        # mirrors the energy too, but the energy of silence is always the same.
        joined_pitch = pitch.clone()
        joined_pitch[:, [1, 2]] = pitch[:, [5, 4]]
        joined_pitch_features = pitch_features.clone()
        joined_pitch_features[:, :, [1, 2]] = pitch_features[:, :, [5, 4]]

        features = self._join(phone, energy, joined_pitch, joined_pitch_features)
        return JoinedFeatures(features, self._to_hz(pitch)), state

    def step(
        self, chunk: torch.Tensor, state: JoinState
    ) -> tuple[JoinedFeatures, JoinState]:
        """Turn [batch, 1, samples] into joined features."""
        phone, energy, pitch, pitch_features, state = self._hear(chunk, state)
        features = self._join(phone, energy, pitch, pitch_features)
        return JoinedFeatures(features, self._to_hz(pitch)), state

    def _hear(
        self, chunk: torch.Tensor, state: JoinState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, JoinState]:
        """Return the phone features, energy, pitch numbers, and pitch features."""
        # The trainer's codebook keeps the speaker, and another stream may change it.
        self.converter.vq.set_target_speaker_ids(
            torch.full((len(chunk),), self.speaker)
        )
        phone, phone_state = self.phone.step(chunk, state.phone)
        scores, energy, pitch_state = self.pitch.step(chunk, state.pitch)
        pitch, pitch_features = self.estimator.sample_pitch(
            scores, return_features=True
        )
        # Same as ConverterNetwork.forward(), trainer lines 2436 to 2452.
        highest = self.converter.pitch_bins - 1
        pitch = (pitch + self.pitch_steps).clamp(1, highest)
        return phone, energy, pitch, pitch_features, JoinState(phone_state, pitch_state)

    def _join(
        self,
        phone: torch.Tensor,
        energy: torch.Tensor,
        pitch: torch.Tensor,
        pitch_features: torch.Tensor,
    ) -> torch.Tensor:
        """Add the five parts together, frame by frame."""
        converter = self.converter
        # Give every phone frame the same strength, as in trainer lines 2313 to 2319.
        # The loudness comes from the energy instead.
        power = phone.square().mean(1, keepdim=True)
        phone = phone * (1.0 / (power + torch.finfo(torch.float32).eps).sqrt())
        # Same order as ConverterNetwork.forward(), trainer lines 2474 to 2488.
        joined = (
            converter.embed_phone(phone)
            + converter.embed_quantized_pitch(pitch).transpose(1, 2)
            + converter.embed_pitch_features(torch.cat([energy, pitch_features], dim=1))
            + self.voice
        )
        return torch.nn.functional.silu(joined)

    def _to_hz(self, pitch: torch.Tensor) -> torch.Tensor:
        steps_per_octave = self.estimator.pitch_bins_per_octave
        return LOWEST_PITCH * 2.0 ** (pitch.float() / steps_per_octave)
