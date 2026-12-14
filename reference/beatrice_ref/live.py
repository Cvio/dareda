"""The loop of the live demo, without the sound card.

Three things happen at the same time:

- the microphone calls `hear()` with new samples,
- the headphones call `play()` for the next samples,
- the main program calls `convert_next()` again and again.

How far behind we are is the audio that waits to be converted, plus the converted
audio that waits to be played. While all goes well, that never changes, because sound
comes in as fast as it goes out.
"""

import math
import threading
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import torch

INPUT_PER_MS = 16
OUTPUT_PER_MS = 24


class Readout(NamedTuple):
    """What the demo shows."""

    behind_ms: float  # Waiting to be converted, plus waiting to be played.
    level_db: float  # The loudest sample of the newest chunk. 0 is the maximum.
    loudest_db: float  # The same, for the whole run.
    chunks: int
    dropped: int  # How many times waiting input was dropped.
    dropped_ms: float
    late: int  # Chunks that came after the headphones had run out of sound.
    silence_ms: float  # How much silence the headphones played because of that.
    average_ms: float  # Time to convert one chunk.
    slowest_ms: float


def decibels(peak: float) -> float:
    """Return a level in dB. 0 is the maximum, and -120 stands for silence."""
    return 20 * math.log10(max(peak, 1e-6))


class LiveLoop:
    """Passes sound from the microphone, through the converter, to the headphones.

    converter: a `StreamingConverter`.
    chunk_ms: how much audio to convert at a time. A multiple of 10.
    processing_ms: how long one chunk may take before the sound has a gap.
    target_ms: how far behind the loop is while all goes well.

    A chunk that takes too long leaves a gap in the sound, and everything after it
    would stay late. So once the loop is a whole chunk too far behind, it drops the
    oldest audio that waits to be converted. It never drops converted audio. So the
    converter hears a sound with a short skip, and its memory stays in one line.
    """

    def __init__(
        self,
        converter: Any,
        chunk_ms: int,
        processing_ms: float,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.converter = converter
        self.state = converter.start()
        self.clock = clock
        self.chunk_ms = chunk_ms
        self.chunk_samples = chunk_ms * INPUT_PER_MS
        self.target_ms = chunk_ms + processing_ms

        # The sound card's threads and the main program share these.
        self.lock = threading.Lock()
        self.waiting = np.zeros(0, dtype=np.float32)  # To be converted, 16 kHz.
        silence = round(self.target_ms * OUTPUT_PER_MS)
        self.ready = np.zeros(silence, dtype=np.float32)  # To be played, 24 kHz.
        self.hearing = False  # The microphone has started.
        self.stopping = False  # It has stopped, so nothing may be dropped.
        self.finished = False  # All is converted, so running out is no longer late.
        self.ran_out = False  # The headphones wait for the next chunk.
        self.silent_samples = 0

        self.dropped = 0
        self.dropped_samples = 0
        self.late = 0
        self.chunks = 0
        self.level = 0.0
        self.loudest = 0.0
        self.total_seconds = 0.0
        self.slowest_seconds = 0.0

    def hear(self, samples: np.ndarray) -> None:
        """Take new samples from the microphone: 16 kHz, mono."""
        with self.lock:
            if self.stopping:
                return
            self.hearing = True
            self.waiting = np.concatenate([self.waiting, samples])

    def play(self, count: int) -> np.ndarray:
        """Return the next `count` samples for the headphones: 24 kHz, mono."""
        sound = np.zeros(count, dtype=np.float32)
        with self.lock:
            if not self.hearing:
                return sound
            found = self.ready[:count]
            self.ready = self.ready[count:]
            if len(found) < count and not self.finished:
                self.ran_out = True
                self.silent_samples += count - len(found)
        sound[: len(found)] = found
        return sound

    def convert_next(self) -> bool:
        """Convert one chunk. Returns False if the chunk is not complete yet."""
        with self.lock:
            if len(self.waiting) < self.chunk_samples:
                return False
            self._drop_if_too_late()
            if len(self.waiting) < self.chunk_samples:
                return False
            chunk = self.waiting[: self.chunk_samples]
            self.waiting = self.waiting[self.chunk_samples :]

        # The lock is open here, so the sound card never waits for the converter.
        start = self.clock()
        output, self.state = self.converter.step(
            torch.from_numpy(chunk)[None, None], self.state
        )
        seconds = self.clock() - start

        with self.lock:
            self.ready = np.concatenate([self.ready, output[0].numpy()])
            self.late += self.ran_out
            self.ran_out = False
        self.chunks += 1
        self.level = float(np.abs(chunk).max())
        self.loudest = max(self.loudest, self.level)
        self.total_seconds += seconds
        self.slowest_seconds = max(self.slowest_seconds, seconds)
        return True

    def finish(self) -> None:
        """Stop listening, and convert all that is left.

        It adds the silence that pushes the last sound out of the converter
        (decision D48). The headphones still have to play what is ready.
        """
        with self.lock:
            self.stopping = True
            silence = self.converter.flush_samples
            silence += -(len(self.waiting) + silence) % self.chunk_samples
            self.waiting = np.pad(self.waiting, (0, silence))
        while self.convert_next():
            pass
        with self.lock:
            self.finished = True

    def readout(self) -> Readout:
        """Return the numbers to show. Call it between two chunks."""
        with self.lock:
            return Readout(
                behind_ms=self._behind_ms(),
                level_db=decibels(self.level),
                loudest_db=decibels(self.loudest),
                chunks=self.chunks,
                dropped=self.dropped,
                dropped_ms=self.dropped_samples / INPUT_PER_MS,
                late=self.late,
                silence_ms=self.silent_samples / OUTPUT_PER_MS,
                average_ms=1000 * self.total_seconds / max(self.chunks, 1),
                slowest_ms=1000 * self.slowest_seconds,
            )

    def _behind_ms(self) -> float:
        waiting_ms = len(self.waiting) / INPUT_PER_MS
        return waiting_ms + len(self.ready) / OUTPUT_PER_MS

    def _drop_if_too_late(self) -> None:
        """Drop the oldest waiting audio, to get back to the normal delay."""
        too_late_ms = self._behind_ms() - self.target_ms
        # Sound cards deliver in bursts, so a little too late is normal.
        if self.stopping or too_late_ms < self.chunk_ms:
            return
        count = min(round(too_late_ms * INPUT_PER_MS), len(self.waiting))
        self.waiting = self.waiting[count:]
        self.dropped += 1
        self.dropped_samples += count
