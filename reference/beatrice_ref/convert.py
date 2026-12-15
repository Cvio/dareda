"""Convert one whole clip offline. This is the trusted golden reference."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from dareda.noise import excitation, starting_phase

from beatrice_ref import vocoder
from beatrice_ref.pitch import nearest_in_table
from beatrice_ref.streaming_layers import FRAME_SAMPLES, SILENT_START_FRAMES
from beatrice_ref.upstream import load_trainer

OUTPUT_FRAME_SAMPLES = 240  # Output samples in one 10 ms frame, at 24 kHz.

# The model fills the start of its pitch track with a mirror copy of later frames.
# With fewer than 5 frames there is not enough to mirror, and it crashes (D20).
SHORTEST_CLIP = 5 * FRAME_SAMPLES


def convert(
    converter: Any,
    audio: np.ndarray,
    seed: int,
    history_frames: int | None = None,
    pitch_shift: float = 0.0,
    formant_shift: float = 0.0,
    silent_start: bool = False,
    speaker: int = 0,
) -> np.ndarray:
    """Convert 16 kHz mono audio to 24 kHz mono audio.

    converter: the model from `load_converter()`.
    audio: float32 samples, shape [samples]. A leftover shorter than one frame at
        the end is ignored.
    seed: picks the noise. The same audio and seed always give the same output.
    history_frames: how far back the phone extractor's attention may look, as in
        streaming. `None` means no limit, which is what the trainer does.
    pitch_shift: in semitones. The model rounds it to the nearest 1/8.
    formant_shift: from -2 to +2 semitones, in steps of 0.5. Higher sounds like a
        smaller person.
    silent_start: convert as if 60 ms of silence came first, as in streaming. The
        output for that silence is cut off again, so nothing moves in time. It also
        takes each pitch in Hz from the same table as streaming (decision D43).
    speaker: the number of the target voice. The golden files use 0.
    Returns 240 float32 samples for each whole 160-sample input frame.
    """
    shortest = FRAME_SAMPLES if silent_start else SHORTEST_CLIP
    if len(audio) < shortest:
        raise ValueError(f"need at least {shortest} samples, got {len(audio)}")
    check_formant_shift(formant_shift)
    # Cut the leftover first. The model looks ahead, so it would hear those samples.
    audio = audio[: len(audio) // FRAME_SAMPLES * FRAME_SAMPLES]
    silent_frames = SILENT_START_FRAMES if silent_start else 0
    silence = np.zeros(silent_frames * FRAME_SAMPLES, dtype=np.float32)
    audio = np.concatenate([silence, audio])

    phone_extractor = converter.frozen_modules["phone_extractor"]
    with (
        torch.inference_mode(),
        repeatable_math(),
        _noise_by_position(seed, pitch_from_table=silent_start),
        limited_history(phone_extractor.backbone, history_frames),
    ):
        output = converter(
            torch.from_numpy(audio)[None, None],
            target_speaker_id=torch.tensor([speaker]),
            formant_shift_semitone=torch.tensor([float(formant_shift)]),
            pitch_shift_semitone=torch.tensor([float(pitch_shift)]),
        )
    return output[0, 0, silent_frames * OUTPUT_FRAME_SAMPLES :].numpy()


def check_formant_shift(semitones: float) -> None:
    """Raise an error for a formant shift that the model was not trained on."""
    if not (-2 <= semitones <= 2 and semitones % 0.5 == 0):
        raise ValueError(
            f"formant shift must be -2 to +2 in steps of 0.5, got {semitones}"
        )


@contextmanager
def limited_history(stack: Any, frames: int | None) -> Iterator[None]:
    """Let a stack's self-attention see only the newest `frames` frames.

    The current frame counts as one of them. Attention looks at every 4th frame, so
    the limit must be a multiple of 4. `None` changes nothing.
    """
    if frames is None:
        yield
        return
    if frames <= 0 or frames % 4 != 0:
        raise ValueError(f"history must be a positive multiple of 4, got {frames}")

    def hide_old_frames(_: Any, inputs: Any, options: dict[str, Any]) -> Any:
        # In the mask, row = current frame, column = past frame, True = hidden.
        mask = options["attn_mask"]
        too_old = torch.ones_like(mask).tril(-(frames // 4))
        # `is_causal` would let PyTorch ignore the mask and use its own.
        return inputs, {**options, "attn_mask": mask | too_old, "is_causal": False}

    hooks = [
        block.mha.register_forward_pre_hook(hide_old_frames, with_kwargs=True)
        for block in stack.convnext
    ]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def repeatable_math() -> Iterator[None]:
    """Make PyTorch round the same way every time on this machine.

    Three things change the order of PyTorch's additions, and so the rounding:
    - CPU threads that finish in a varying order. The deterministic setting fixes it.
    - The number of CPU threads. This uses one.
    - The kind of CPU core the program started on. The oneDNN math library (PyTorch
      calls it mkldnn) adapts to each kind, so this turns it off.

    These settings belong to the whole Python process, so the caller's own values
    are put back afterwards.
    """
    caller_threads = torch.get_num_threads()
    caller_mode = torch.get_deterministic_debug_mode()
    caller_onednn = torch.backends.mkldnn.enabled
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    try:
        yield
    finally:
        torch.backends.mkldnn.enabled = caller_onednn
        torch.set_num_threads(caller_threads)
        torch.set_deterministic_debug_mode(caller_mode)


@contextmanager
def _noise_by_position(seed: int, pitch_from_table: bool) -> Iterator[None]:
    """Make the trainer's vocoder use our two functions, with our noise."""
    trainer = load_trainer()
    original_functions = trainer.overlap_add, trainer.generate_noise

    def overlap_add(
        ir_amp: torch.Tensor,
        ir_phase: torch.Tensor,
        window: torch.Tensor,
        pitch: torch.Tensor,
        hop_length: int,
        delay: int,
        sr: float,
    ) -> torch.Tensor:
        if pitch_from_table:
            pitch = nearest_in_table(pitch)
        initial_phase = torch.tensor([starting_phase(seed)])
        return vocoder.overlap_add(
            ir_amp, ir_phase, window, pitch, initial_phase, hop_length, delay, sr
        )

    def generate_noise(
        aperiodicity: torch.Tensor, delay: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_noise = excitation(seed, first_frame=0, frames=aperiodicity.size(2))
        return vocoder.generate_noise(
            aperiodicity, torch.from_numpy(raw_noise)[None], delay
        )

    trainer.overlap_add, trainer.generate_noise = overlap_add, generate_noise
    try:
        yield
    finally:
        trainer.overlap_add, trainer.generate_noise = original_functions
