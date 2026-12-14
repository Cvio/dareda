"""The live demo's loop, with a fake sound card and a fake clock."""

from typing import Any

import numpy as np
import pytest
import torch
from beatrice_ref.files import read_clip
from beatrice_ref.live import LiveLoop
from beatrice_ref.streaming_converter import StreamingConverter, stream_clip
from matching import CLIPS_FOLDER, assert_matches

CHUNK_MS = 40
PROCESSING_MS = 30  # What the loop allows for converting one chunk.


class FakeConverter:
    """Gives each sample back 1.5 times as fast, without a delay of its own.

    It remembers what it heard, and takes as long as the test tells it to.
    """

    flush_samples = 480

    def __init__(self) -> None:
        self.heard: list[np.ndarray] = []
        self.take_time = lambda: None

    def start(self) -> int:
        return 0

    def step(self, chunk: torch.Tensor, state: int) -> tuple[torch.Tensor, int]:
        assert state == len(self.heard), "the converter's memory was not passed on"
        self.take_time()
        self.heard.append(chunk[0, 0].numpy().copy())
        return chunk[0].repeat_interleave(3, dim=1)[:, ::2], state + 1


class FakeSoundCard:
    """A microphone and headphones that both work in steps of 10 ms.

    Time passes only while a chunk is converted, or while nothing is ready.
    """

    def __init__(self, sound: np.ndarray, converter: Any, times: list[float]) -> None:
        """`times` holds how long each chunk takes, in ms. The last one repeats."""
        self.sound = sound
        self.now_ms = 0.0
        self.ticks = 0
        self.played: list[np.ndarray] = []
        self.times = list(times)
        self.loop = LiveLoop(
            converter, CHUNK_MS, PROCESSING_MS, clock=lambda: self.now_ms / 1000
        )
        if isinstance(converter, FakeConverter):
            converter.take_time = self.take_time

    def take_time(self) -> None:
        self.pass_time(self.times.pop(0) if len(self.times) > 1 else self.times[0])

    def pass_time(self, ms: float) -> None:
        self.now_ms += ms
        while (self.ticks + 1) * 10 <= self.now_ms:
            block = self.sound[self.ticks * 160 : (self.ticks + 1) * 160]
            if len(block):
                self.loop.hear(block)
            self.played.append(self.loop.play(240))
            self.ticks += 1

    def run(self) -> None:
        """Run until the microphone has nothing left."""
        while self.ticks * 160 < len(self.sound):
            if not self.loop.convert_next():
                self.pass_time(1)

    def stop(self) -> None:
        """Stop the microphone, and play everything that is left."""
        self.loop.finish()
        while self.loop.readout().behind_ms > 0:
            self.pass_time(1)

    def output(self) -> np.ndarray:
        return np.concatenate(self.played)


def counting(ms: int) -> np.ndarray:
    """Return a sound whose samples are 1, 2, 3, and so on, so each has a name."""
    return np.arange(1, ms * 16 + 1, dtype=np.float32)


def test_sound_passes_through_complete_and_at_a_steady_delay() -> None:
    converter = FakeConverter()
    sound = counting(ms=2000)
    card = FakeSoundCard(sound, converter, times=[20, 30, 5, 29])
    card.run()

    heard = np.concatenate(converter.heard)
    np.testing.assert_array_equal(heard, sound[: len(heard)])
    # The delay is the chunk plus the time allowed for converting it.
    output = card.output()
    late = (CHUNK_MS + PROCESSING_MS) * 24
    assert not output[:late].any()
    expected = np.repeat(sound, 3)[::2]
    np.testing.assert_array_equal(output[late:], expected[: len(output) - late])


def test_headphones_stay_silent_until_the_microphone_starts() -> None:
    loop = LiveLoop(FakeConverter(), CHUNK_MS, PROCESSING_MS)
    for _ in range(50):
        assert not loop.play(240).any()
    played = []
    for block in counting(ms=40).reshape(4, 160):
        loop.hear(block)
        played.append(loop.play(240))
    assert loop.convert_next()
    # All of the silence at the start was still there.
    played.append(loop.play(100 * 24))
    sound = np.concatenate(played)
    assert int(sound.nonzero()[0][0]) == (CHUNK_MS + PROCESSING_MS) * 24


def gaps_ms(output: np.ndarray) -> float:
    """Return how much silence was played, beyond the planned silence at the start."""
    return (output == 0).sum() / 24 - (CHUNK_MS + PROCESSING_MS)


def lateness_ms(output: np.ndarray) -> np.ndarray:
    """Return how late each sound is, worked out from the name of its sample."""
    places = output.nonzero()[0]
    return places / 24 - (output[places] - 1) / 16


def test_one_slow_chunk_makes_a_gap_and_then_the_delay_recovers() -> None:
    converter = FakeConverter()
    sound = counting(ms=2000)
    # The 6th chunk takes 130 ms, which is 100 ms more than the loop allows.
    card = FakeSoundCard(sound, converter, times=[20] * 5 + [130, 20])
    card.run()

    readout, output = card.loop.readout(), card.output()
    assert readout.late == 1
    assert readout.silence_ms == gaps_ms(output) == pytest.approx(100, abs=10)
    assert readout.dropped == 1
    assert readout.dropped_ms == pytest.approx(readout.silence_ms)
    target = CHUNK_MS + PROCESSING_MS
    assert readout.behind_ms == pytest.approx(target, abs=1)
    late = lateness_ms(output)
    assert late[0] == pytest.approx(target, abs=0.1)
    assert late[-1] == pytest.approx(target, abs=0.1)
    # The oldest audio was dropped, so only the slow chunk itself was played late.
    assert (late > target + 1).sum() <= CHUNK_MS * 24

    # The dropped sound is one piece of the input. The output lost nothing halfway.
    heard = np.concatenate(converter.heard)
    jumps = np.diff(heard)
    assert sorted(set(jumps)) == [1, 1 + readout.dropped_ms * 16]
    played = output[output != 0]
    np.testing.assert_array_equal(played, np.repeat(heard, 3)[::2][: len(played)])


def test_a_small_delay_is_not_worth_a_drop() -> None:
    # 20 ms too slow, once. A drop would cost more than it gives.
    times = [20] * 5 + [50, 20]
    card = FakeSoundCard(counting(ms=1000), FakeConverter(), times)
    card.run()
    readout = card.loop.readout()
    assert (readout.late, readout.dropped) == (1, 0)
    assert readout.behind_ms == pytest.approx(CHUNK_MS + PROCESSING_MS + 20, abs=1)


def test_a_converter_that_is_always_too_slow_never_falls_far_behind() -> None:
    converter = FakeConverter()
    sound = counting(ms=10_000)
    card = FakeSoundCard(sound, converter, times=[60])
    card.run()
    readout, output = card.loop.readout(), card.output()
    # Without drops, it would end more than 3 seconds behind.
    assert lateness_ms(output).max() <= CHUNK_MS + PROCESSING_MS + CHUNK_MS + 60
    assert readout.late > 50
    assert readout.dropped > 50
    assert readout.silence_ms == gaps_ms(output)
    # Every sample was converted, dropped, or is still waiting.
    converted = sum(len(chunk) for chunk in converter.heard)
    accounted = converted + readout.dropped_ms * 16 + len(card.loop.waiting)
    assert accounted == len(sound)
    assert (np.diff(np.concatenate(converter.heard)) >= 1).all()


def test_stopping_mid_chunk_converts_everything_and_the_flush_silence() -> None:
    converter = FakeConverter()
    # It ends 57 samples before the end of a chunk. So filling up that chunk is not
    # enough to push the sound out.
    sound = counting(ms=1000)[:-57]
    card = FakeSoundCard(sound, converter, times=[20])
    card.run()
    card.stop()
    heard = np.concatenate(converter.heard)
    np.testing.assert_array_equal(heard[: len(sound)], sound)
    assert len(heard) >= len(sound) + converter.flush_samples
    assert len(heard) % 160 == 0
    assert not heard[len(sound) :].any()
    assert card.output().max() == sound[-1]  # It was also played.
    card.loop.play(2400)  # Silence after the end is not a gap.
    readout = card.loop.readout()
    assert (readout.late, readout.dropped, readout.behind_ms) == (0, 0, 0)
    assert readout.silence_ms == 0


def test_nothing_is_dropped_after_the_stop() -> None:
    converter = FakeConverter()
    loop = LiveLoop(converter, CHUNK_MS, PROCESSING_MS)
    sound = counting(ms=400)  # Far too much waiting, at the moment of the stop.
    loop.hear(sound)
    loop.finish()
    np.testing.assert_array_equal(np.concatenate(converter.heard)[: len(sound)], sound)
    assert loop.readout().dropped == 0


def test_the_microphone_is_ignored_after_the_stop() -> None:
    converter = FakeConverter()
    loop = LiveLoop(converter, CHUNK_MS, PROCESSING_MS)
    loop.hear(counting(ms=40))
    loop.finish()
    before = len(converter.heard)
    loop.hear(counting(ms=400))
    assert not loop.convert_next()
    assert len(converter.heard) == before


def test_readout_shows_levels_and_times() -> None:
    sound = np.full(80 * 16, 0.5, dtype=np.float32)
    sound[40 * 16 :] = -0.1  # Negative samples are just as loud.
    converter = FakeConverter()
    card = FakeSoundCard(sound, converter, times=[10, 20])
    assert card.loop.readout().level_db == -120  # Silence, and no chunk yet.
    card.run()
    while card.loop.convert_next():
        pass
    readout = card.loop.readout()
    assert readout.chunks == 2
    assert readout.level_db == pytest.approx(-20, abs=0.01)
    assert readout.loudest_db == pytest.approx(-6.02, abs=0.01)
    assert readout.average_ms == pytest.approx(15)
    assert readout.slowest_ms == pytest.approx(20)


@pytest.mark.usefixtures("one_thread")
@torch.no_grad()
def test_real_speech_through_the_loop_equals_the_streamed_clip(converter: Any) -> None:
    speech = read_clip(CLIPS_FOLDER / "speech.wav")[8000:24077]
    layer = StreamingConverter(converter)
    card = FakeSoundCard(speech, layer, times=[20])
    card.run()
    card.stop()
    late = round((CHUNK_MS + PROCESSING_MS) * 24) + layer.delay_samples
    expected = torch.from_numpy(stream_clip(converter, speech))
    ours = torch.from_numpy(card.output())[late : late + len(expected)]
    assert_matches("live demo loop", ours, expected)
