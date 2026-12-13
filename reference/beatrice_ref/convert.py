"""Convert one whole clip offline. This is the trusted golden reference."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from dareda.noise import excitation, starting_phase

from beatrice_ref import vocoder
from beatrice_ref.upstream import load_trainer

FRAME_SAMPLES = 160  # Input samples in one 10 ms frame, at 16 kHz.

# The model fills the start of its pitch track with a mirror copy of later frames.
# With fewer than 5 frames there is not enough to mirror, and it crashes (D20).
SHORTEST_CLIP = 5 * FRAME_SAMPLES


def convert(converter: Any, audio: np.ndarray, seed: int) -> np.ndarray:
    """Convert 16 kHz mono audio to 24 kHz mono audio, with speaker 0.

    converter: the model from `load_converter()`.
    audio: float32 samples, shape [samples]. A leftover shorter than one frame at
        the end is ignored.
    seed: picks the noise. The same audio and seed always give the same output.
    Returns 240 float32 samples for each whole 160-sample input frame.
    """
    if len(audio) < SHORTEST_CLIP:
        raise ValueError(f"need at least {SHORTEST_CLIP} samples, got {len(audio)}")
    # Cut the leftover first. The model looks ahead, so it would hear those samples.
    audio = audio[: len(audio) // FRAME_SAMPLES * FRAME_SAMPLES]

    with torch.inference_mode(), _repeatable_math(), _noise_by_position(seed):
        output = converter(
            torch.from_numpy(audio)[None, None],
            target_speaker_id=torch.tensor([0]),
            formant_shift_semitone=torch.tensor([0.0]),
            pitch_shift_semitone=torch.tensor([0.0]),
        )
    return output[0, 0].numpy()


@contextmanager
def _repeatable_math() -> Iterator[None]:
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
def _noise_by_position(seed: int) -> Iterator[None]:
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
