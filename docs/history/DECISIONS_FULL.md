# Decisions: the full log

> **History.** Paths and file names here are from the time of writing, and may have moved since.

## BLUF

This log records each project choice, the reason, and the measurements behind it. The short list is in [DECISIONS.md](../DECISIONS.md).

## Outline

- **All decisions:** in order. Search for `## D47` to find one.
- **Notes for a possible future singing project:** at the end, low priority.

## D1: Engine language

- **Date:** 2026-12-12
- **Decision:** Python, with NumPy and ONNX Runtime at run time. PyTorch is used only on the dev machine.
- **Why:** every developer on the team can read and change it.
- **Backup plan:** if a part won't export to ONNX cleanly, write that part in NumPy.

## D2: Python versions

- **Date:** 2026-12-12
- **Decision:** support 3.11, 3.12, and 3.13. Develop on 3.12.
- **Why:** the host app uses Python 3.11. The newer versions leave it room to upgrade.
- **NumPy differs by version:** NumPy 2.5 dropped Python 3.11, so 3.11 gets NumPy 2.4.x. The other versions get 2.5.x. The tests must pass on all three.
- **For Phase 7:** NumPy and ONNX Runtime install files are built per Python version. The wheelhouse must include the 3.11 files.

## D3: Offline packaging

- **Date:** 2026-12-12
- **Decision:** a release folder with a wheelhouse (a folder of pre-downloaded Python install files) and `models/`.
- **Why:** it installs with no internet: `pip install --no-index --find-links wheels dareda`.
- **Note:** the wheelhouse must also hold the packages that ONNX Runtime needs. In version 1.32.0 these are `flatbuffers`, `packaging`, and `protobuf`.

## D4: Host interface

- **Date:** 2026-12-12
- **Decision:** one Python class, `dareda.Engine`. It takes and returns float32 mono NumPy arrays.
- **Why:** the host app is Python, so a class is the simplest way in. The same number of samples come out as went in, after a fixed delay.

## D5: Trainer download

- **Date:** 2026-12-12
- **Decision:** clone the trainer without its large files. Fetch the three pretrained models (about 175 MB) when a step needs them.
- **Why:** nothing in Phase 0, step 2 uses them. The rest of the 456 MB is mostly training audio.
- **Changed on 2026-12-14:** a fresh clone had no models, and nothing said where to get them. `tools/fetch_models.py` now downloads the three files straight from the pinned commit, and checks their hashes. Cloning the trainer is no longer needed, because its code is in `reference/upstream/`.

## D6: Trainer files we keep

- **Date:** 2026-12-12
- **Decision:** keep `beatrice_trainer/__main__.py`, `LICENSE`, `README.md`, `pyproject.toml`, and `assets/README.md` in `reference/upstream/`.
- **Why:** `pyproject.toml` lists the trainer's dependencies. `README.md` has a License section. `assets/README.md` lists their training data.
- **Changed in step 4:** `README.md` was added, because its License section covers the models, and `assets/README.md` has none for them.

## D7: Dev packages

- **Date:** 2026-12-12
- **Decision:** add `torch`, `torchaudio`, `soundfile`, `pyworld`, `tqdm`, and `tensorboard` to the dev group. Use the CPU-only PyTorch build.
- **Why:** the trainer imports all of them at the top of its file. Real packages let it run exactly as written.
- **Note:** the trainer needs `torchaudio` below 2.9, which holds PyTorch at 2.8.0. None of these packages ship.

## D8: Loading the trainer

- **Date:** 2026-12-12
- **Decision:** load it through `load_trainer()` in `reference/torch_ref/upstream.py`.
- **Why:** tests and tools share one clear way in, and the trainer file stays untouched.

## D9: License review

- **Date:** 2026-12-14. It replaces an entry from 2026-12-12 about sharing the pretrained models.
- **Decision:** a person reviews all licenses, from the original sources. Claude never judges them. The repo holds no license judgments.
- **What we keep:** a to-check list, [LICENSE_REVIEW.md](../LICENSE_REVIEW.md). A test checks that every shipped package and every model file is on it.
- **Rule:** ask first before adding any file to `dist/`, or sharing anything outside the team.

## D10: Prenet dropout

- **Date:** 2026-12-12
- **Decision:** `load_converter()` sets the dropout in the trainer's `CrossAttention` to 0. *Dropout* is a training trick that randomly switches off some values.
- **Why:** the trainer leaves it on even in eval mode, so the same input gives a different output each time. No test could match that.
- **Effect:** our golden reference differs slightly from the trainer's own test conversions. No trainer file is edited.
- **See also:** D34 and D43, our other deliberate changes to the trainer's behavior.

## D11: Test speaker

- **Date:** 2026-12-12
- **Decision:** all tests use speaker 0 of the base checkpoint, which has 200 speakers.
- **Why:** one fixed speaker keeps results comparable. The trainer also starts every new voice from speaker 0.
- **Revisit:** other speakers can be tried at the Phase 1 listening check.

## D12: Host app facts

- **Date:** 2026-12-12
- **What this is:** facts about the host app, from its developer. They guide Phases 5 to 7.

### ONNX Runtime

- The host app does video streaming and already runs ONNX models. It likely has `onnxruntime` installed.
- **Rule:** Dareda must work with the host's `onnxruntime` version.
- **Open item:** that version comes later.
- **Open item:** also ask which package it is. `onnxruntime-gpu` and `onnxruntime-directml` install into the same folder as `onnxruntime`, so installing two of them together can break both.

### Delay

- The host syncs audio and video itself, using `engine.latency`.
- **Rule:** the engine's delay stays fixed and is reported exactly. It never varies with chunk size or load.

## D13: Noise generator

- **Date:** 2026-12-12
- **Decision:** SplitMix64, written by us. The starting phase and the aperiodic noise use separate streams.
- **Why:** it is short, easy to read, and easy to rebuild in another language. Published values prove our version is right.
- **Streams:** each one owns its own block of positions, so two streams can never share one. The recipe is in `NOISE_SPEC.md`.
- **For step 3:** positions map to absolute output sample numbers, including the trainer's extra hop and delay trim in `generate_noise`.

## D14: Noise code

- **Date:** 2026-12-12
- **Decision:** one copy, in `src/dareda/noise.py`. The reference imports it.
- **Why:** two copies could drift apart.
- **Rule:** the reference may import `dareda`. `dareda` must never import the reference.

## D15: Where noise position 0 sits

- **Date:** 2026-12-12
- **Decision:** position 0 is the first random value the trainer draws. Frame F starts at `F * 240`. Final output sample N uses position `N + 120`.
- **Why:** positions are never negative. The other choice, starting at the first final output sample, needs 120 negative positions.
- **Details:** `NOISE_SPEC.md`, "Positions in the vocoder".

## D16: Float64 in the vocoder copies

- **Date:** 2026-12-12
- **Decision:** add it in Phase 2, with its own tests. The Phase 1 copies are float32, like the trainer.
- **Why:** Phase 1 then proves one thing: only the source of randomness changed.
- **Known gap:** given float64, the trainer's `overlap_add` crashes and its `generate_noise` silently returns float32.

## D17: Repeatable mode

- **Date:** 2026-12-12
- **Decision:** `convert()` always turns on PyTorch's deterministic setting, uses one CPU thread, and turns oneDNN off. It puts the caller's own settings back afterwards, even after a crash. *oneDNN* is a math library inside PyTorch, which calls it `mkldnn`.

| Setting | Without it, the output moves by up to | Because |
| --- | --- | --- |
| Deterministic setting | 3e-8 | Threads add numbers in a varying order. |
| One thread | 5e-7 | The thread count changes how work is split. |
| oneDNN off | 7e-7 | oneDNN adapts to the kind of CPU core the program starts on. This laptop has two kinds. |

- **Scope:** this is only for the golden reference. The shipped engine uses ONNX Runtime and may round differently by core, which the float32 tolerance allows for.
- **Limit:** "identical" is a promise for one machine. Another CPU or PyTorch version may round differently, so every golden output has a JSON record of both.

## D18: Test clips

- **Date:** 2026-12-12
- **Decision:** five clips in `tests/fixtures/clips/`. The last two were added on 2026-12-13.
    - `speech.wav`: Common Voice clip `ja_38833628`, from the trainer's test folder.
    - `low_speech.wav`: a low voice, about 101 Hz. Added because it is the hardest clip for pitch picks: float32 rounding uses 16% of a frame's gap, against less than 2% on the other clips.
    - `sung_scale.wav`: made by a script. 22 notes from 110 Hz to 880 Hz, then one 440 Hz note with vibrato.
    - `silence_then_voice.wav`: one second of silence, then the speech clip.
    - `speech_pause_speech.wav`: the speech clip with 2 seconds of silence inside, where the speaker pauses anyway. This is what a conversation looks like.
- **Why:** speech is the real use. The sung scale is a wide pitch-range test clip: it checks pitch far above and below normal speech. Silence then voice tests the start of the stream.
- **Later:** real recordings may be added. They stay out of Git, and their tests skip when the file is missing.

## D19: Golden output files

- **Date:** 2026-12-12
- **Decision:** golden outputs are float32 `.npy` files (NumPy's own array format), in `tests/fixtures/golden/`.
- **Why:** float WAV files hold a timestamp, so every regeneration would look like a change in Git. `.npy` files don't.
- **Listening:** `tools/convert.py` writes a normal WAV file.

## D20: Shortest clip, and the start of the stream

- **Date:** 2026-12-12
- **Decision:** `convert()` needs at least 800 samples: 5 frames, or 50 ms. It raises a clear error below that. A leftover shorter than one frame is cut off before conversion.

### What crashes, by clip length

| Frames | Cause |
| --- | --- |
| 0 | The phone extractor's filters are longer than the clip. |
| 1 | The pitch features need the change between two frames. |
| 2 | The energy track moves 1 frame later. Its empty first frame is filled by mirroring later frames, and there are too few. |
| 3 or 4 | The pitch track moves 2 frames later, with the same mirror fill. |
| 5 or more | Works. |

### What Phase 2 must plan for

- **The cause for 2 to 4 frames is the start-of-audio padding.** Mirroring copies later frames to the start.
- **Pitch:** output frame 0 uses pitch frame 2, and output frame 1 uses pitch frame 1. After the start, output frame F uses pitch frame F - 2.
- **Energy:** output frame 0 uses energy frame 1. After the start, output frame F uses energy frame F - 1.
- **So** a stream that copies this exactly needs pitch 4 frames (40 ms) earlier at the start than it does later on. The engine's delay must stay fixed (D12), so that would add 40 ms to the whole stream.
- **The other way** is to fill the start with something else. Then the first frames differ from this reference, and the Phase 2 tests must allow for that.
- **Small chunks are fine in principle.** Streaming keeps its past frames, so a chunk may be shorter than 5 frames. Only the very start needs a rule.

## D21: Listening check

- **Date:** 2026-12-12
- **Listening result:** converted speech sounds good for speakers 0 and 100. Each is a different female voice with the same words. The quiet start has no click.
- **On the wide pitch-range clip:** high notes cut in and out. Speech does not do this. The details moved to the notes at the end of this file (D37).
- **Decision:** keep speaker 0 for the tests (D11). They compare numbers between versions, so drop-outs don't matter there.

## D22: Open item, pitch on speech

- **Date:** 2026-12-12
- **Open:** on the speech clip, 23% of the voiced frames are more than 50 cents from the input pitch. The typical difference is 12 cents.
- **Guess, not checked:** these are frames where the voice starts or stops, where pitch is hard to measure.
- **Does not block Phase 1.**

## D23: Listening file names

- **Date:** 2026-12-12
- **Decision:** listening files live in `models/listening/`, which Git ignores. They are numbered in review order:
    - `01_speech_original`, `02_speech_converted`, `03_speech_speaker100`
    - `04_sung_scale_original`, `05_sung_scale_converted`, `06_sung_scale_speaker100`
    - `07_silence_then_voice_original`, `08_silence_then_voice_converted`
- **Also there:** `09_sung_scale_codebook_off`, and `10` to `12`, speech and then the scale at three history limits. `13` and `14` are speech, an 8-second pause, and speech, with 8 s and unlimited history (D38).
- **Later files:** `15` to `20` are a developer's own voice, at two recording levels, for speakers 0 and 100 (D46). `live_<date and time>` files come from the live demo.
- **Archive, 2026-12-14:** `01` to `14` moved to `models/listening/archive/`. `15` to `20`, `Recording.m4a`, and the live runs stay in `models/listening/`.

## D24: Moved, clicks and buzz with the codebook off

- See the notes at the end of this file. It was only heard on the sung scale.

## D25: Moved, a codebook strength setting

- See the notes at the end of this file. It was meant for steadier high notes.

## D26: Streaming tolerances

- **Date:** 2026-12-12
- **Decision:** streaming must match offline within these limits.

| Precision | Largest error | SNR |
| --- | --- | --- |
| float64 | 1e-9 | No limit |
| float32 | 1e-4 of the loudest sample | At least 60 dB |

- **Watching the headroom:** every matching test records its largest error. The test run prints them, and `PROGRESS.md` keeps a table as parts are joined.
- **Rule:** never loosen these to make a test pass without asking first.

## D27: Streaming state

- **Date:** 2026-12-12
- **Decision:** state goes into `step()` and comes back out. Each kind of state is a small `NamedTuple` with named, typed fields.
- **Why:** nothing is hidden, two streams never mix, and ONNX models work the same way.
- **For Phase 6:** the shipped engine must not create new arrays on each call. Its version may update preallocated buffers in place. The sizes allow that: `history` never changes during a stream.

## D28: Warm-up and lookahead

- **Date:** 2026-12-12
- **Decision:** a streaming layer returns as many frames as it gets. It reports its *lookahead*, the number of frames its output is late. The first outputs of a stream are warm-up, and the caller skips them.
- **Layers in a row:** the lookaheads add up. A test checks that the total is exact, and that one frame more or less does not match.
- **Warm-up must be silenced:** a layer's warm-up frames are not silent, but the offline code has silence there. Without a fix, the next layers remember them. In our test this was wrong by about 7% of the peak for the first 0.64 s. So each layer is told how many warm-up frames will reach it, and remembers them as silence.
- **Side-by-side parts are different:** the phone extractor and pitch estimator run side by side, not in a row. There the total is the longest delay, and the faster part must wait. The alignment step must handle that.
- **For `engine.latency`:** the total also includes delays shorter than one frame, and the sample-rate converter. It needs its own exact test on the finished engine.

## D29: Streaming blocks and how real parts are tested

- **Date:** 2026-12-12
- **Decision:** streaming blocks and stacks have their own `step()`, which calls the trainer's own layers. A comment names the trainer lines it follows.
- **Decision:** real parts are tested on inputs recorded from `convert()` at test time, for the sung scale and the speech clip. Nothing large goes into Git. These tests skip without the model files.
- **Windows:** each recording is cut into windows that run side by side as a batch. Together they cover every frame. Each window is 60 frames longer than the part's memory.
- **One thread:** these tests use one CPU thread. With 14 threads, one-frame chunks in float64 were up to 8 times slower.

## D30: Attention history

- **Date:** 2026-12-12
- **Status:** confirmed for speech in D38. The evidence below is from the sung scale.
- **Decision:** the phone extractor's self-attention looks back 8 seconds (800 frames). It is a setting, `HISTORY_FRAMES`.
- **Why a limit:** the trainer looks back without limit, and a stream never ends.
- **Why not 4 s, as planned:** the plan used 4 s because the trainer trains on 4 s clips. The phone extractor was trained separately, so that number may not apply to it.

Drop-outs on the sung scale with speaker 0: the total time a note is more than 6 dB below its loudest point.

| History | Scale alone | Scale after 5.6 s of speech | Memory |
| --- | --- | --- | --- |
| 1 s | 2200 ms | 2645 ms | 2 MB |
| 2 s | 2520 ms | 2830 ms | 4 MB |
| 4 s | 1390 ms | 965 ms | 8 MB |
| 8 s | 1385 ms | 430 ms | 16 MB |
| 16 s | 1385 ms | 250 ms | 33 MB |
| Unlimited | 1385 ms | 250 ms | Grows forever |

- **Offline reference:** `convert()` has an optional `history_frames`. It is unlimited by default, so the golden files and the match with the untouched trainer stay as they are.
- **State:** finished keys and values, so each is computed once. A *key* is what a frame can be matched by. A *value* is what it contributes.
- **Empty is not silent:** at the start of a stream, and for warm-up frames, there is nothing to look at. Attention skips those places.
- **Cross-attention needs no state:** it only looks at the target voice's fixed table.
- **Confirmed by listening** (2026-12-12, `models/listening/10` to `12`, speech and then the sung scale):
  - **4 s:** about 16 or 17 notes play cleanly, then the high notes cut in and out. The final vibrato note is clear.
  - **8 s:** only the 2 or 3 notes before the final note cut out. The final note is clear.
  - **Unlimited:** the same as 8 s. So 8 s gets nearly all the benefit.
- **Limit of this evidence:** one generated scale and one speaker, and no speech.

## D31: Moved, warm start

- See the notes at the end of this file. It was meant for the start of a song. D39 covers silence in a conversation.

## D32: The frame grid is shifted by 40 samples

- **Date:** 2026-12-12
- **Problem:** the phone extractor needs 40 samples (2.5 ms) after a frame ends. Waiting for the whole next frame would waste 120 samples.
- **Decision:** 120 silent samples (`GRID_SHIFT`) go before the audio. Then each 160-sample chunk ends exactly where a frame becomes ready.
- **Start of stream:** offline puts 40 silent samples before the audio. With the shift, frame 0 sees the same 40, so the first frames match exactly. The first output of a stream covers only that silence. It is warm-up, and is skipped.
- **State:** the newest 80 samples. Each frame is recomputed from its 240 samples. Keeping leftovers for each layer would save only about 0.02 ms per frame.
- **Delays are counted in samples:** `lookahead_samples` is 40. The host uses `engine.latency` to sync video, so the total must be exact.
- **Worked out, not yet tested:** for any host chunk size, this part needs 200 samples (12.5 ms): 160 to collect a frame, plus 40. Without the shift it would be 320 (20 ms).
- **For the whole chain, see D47.** Its frames start 40 samples early, so a host's 160-sample chunks end in the right place too.
- **Checked in step 5:** energy needs 200 samples after a frame ends, and pitch needs 360. That is 1 and 2 whole frames more than the phone features' 40. So one shift serves all three.

## D33: Codebook tests, and an open question for Phase 4

- **Date:** 2026-12-12
- **Decision:** test the phone features before the codebook, then the codebook's 4 picks for every frame, then the output after it.
- **Why:** the codebook picks the 4 nearest of 512 entries. If the 4th and 5th nearly tie, rounding can flip the pick. One flip typically changes that frame by about 20%.
- **Result:** no pick flipped. The output after the codebook is identical. The margins are in `PROGRESS.md`.
- **Open for Phase 4:** ONNX Runtime rounds differently. If a rare flip happens only where the gap is smaller than the rounding error, do we allow it?
- **Rule for judging a flip** (step 5): compare that frame's gap with the rounding error in that same frame, for every flipped frame. Don't only count flips. If the gap is about the size of the rounding error, rounding did it. If the gap is much larger, it is a bug. The tests print both numbers for each flipped frame.
- **Seen on real speech on 2026-12-14:** with other math settings (oneDNN on), one pitch pick out of 1,907 frames flipped. The vocoder adds the pitch up, so from then on every pulse sat in a slightly different place. The sound is as good, but the samples never match again. So in Phase 4, one harmless flip can fail a sample-by-sample test.

## D34: Deliberate change, one check left out of the pitch features

- **Date:** 2026-12-13
- **Decision:** `reference/torch_ref/pitch.py` is our own copy of the trainer's `extract_pitch_features`. It leaves out one check (an `assert`).
- **What the check did:** it stopped the program when rounding made a value lower than -0.001. The next line already sets all negative values to 0.
- **Why it's out:** it crashes on very loud audio. A 100 Hz tone at 4 times full scale passes, and at 8 times it crashes. Live audio must not stop.
- **Same results otherwise:** tests show the copy equals the trainer to the last bit, on all clips and at every loudness the trainer survives.
- **The other deliberate changes** to the trainer's behavior are D10 (dropout) and D43 (the pitch table).

## D35: Open item for Phase 5, report input that is far too loud

- **Date:** 2026-12-13
- **Idea:** the engine notices input far beyond full scale, and tells the host with a counter or a flag.
- **Why:** since D34, such audio no longer crashes. It must be visible, not silent.
- **To settle then:** the limit, and whether it is a counter or a flag.

## D36: Quick and full test runs

- **Date:** 2026-12-13
- **Decision:** slow tests are marked `slow`. `tools/run_tests.py` runs all three Python versions side by side.

| When | What runs | Command |
| --- | --- | --- |
| While building | Quick tests, all three versions | `uv run python tools/run_tests.py quick` |
| Before each commit | Quick tests on 3.11 and 3.13, everything on 3.12 | `uv run python tools/run_tests.py commit` |
| Before each push | Everything, all three versions | `uv run python tools/run_tests.py push` |

- **Why:** one full run takes over 7 minutes, and it grows with each step.
- **Times go out of date.** The times below are from step 5. `DEVELOPING.md` has the current ones.
- **Measured:** three full runs side by side took 9 minutes. One after another, the smaller suite of step 4 took about 20. The quick run takes about 2.
- **What the quick run skips:** streaming the real model parts, making the fixtures again, the CPU core test, and the check that every pretrained weight loads.
- **Plain `uv run pytest` still runs everything.**

## D37: Correction, singing is not the goal

- **Date:** 2026-12-13
- **Decision:** Dareda is a conversational voice converter for a video-streaming host, like Beatrice 2. Singing is not a goal. It may become a separate project later.
- **What went wrong:** earlier messages named singing as the main use, by mistake. D18, D21, D24, D25, D30, D31, and parts of the plan were written on that basis.
- **What changed:** those entries are reworded. High-note items moved to the notes at the end of this file. Everything we measured is kept.
- **What stays:** the sung scale and its tests, as a wide pitch-range test clip.
- **Rule from now on:** choose settings by measuring speech.
- **Added on 2026-12-14:** singing is still out of scope. But a second user wants to convert music videos (D54). So the high-note notes at the end of this file gain priority after Phase 7.

## D38: History length for speech

- **Date:** 2026-12-13
- **Decision:** keep 8 s. `HISTORY_FRAMES` stays at 800.
- **The reason, from the first check:** 8 s matched unlimited after a 2 s pause, 4 s did not, and the cost is small.
- **That reason did not hold up on more speakers.** On eight clips, 4 s and 8 s score the same. The table is below.
- **What still supports 8 s:** it does no harm in ordinary talk, it is closer to the trainer's unlimited history, and it costs little.
- **If memory or speed gets tight in Phase 6:** 4 s is a safe fallback on these numbers.
- **Cost of 8 s over 4 s:** about 8 MB more memory, and about 0.02 ms more work for each 10 ms frame.

### How we measured

- Each clip was cut at a natural pause into two parts. Each part was converted with the other part before it, for output speakers 0 and 100.
- *Sound match* is how close the phone features of the output are to those of the input, from 0 to 1. Higher means the words survive better.
- **For scale:** changing only the noise seed moves it by 0.002. A far too short history of 0.24 s lowers it by 0.043.

### Wider check: eight clips, 32 cases

These are the trainer's eight test clips. Their typical pitch runs from 101 to 259 Hz. "12 s of talk" is the other part, repeated.

| History | Talk, no pause | 12 s of talk | After a 2 s pause | After an 8 s pause |
| --- | --- | --- | --- | --- |
| 2 s | 0.889 | 0.887 | 0.888 | 0.880 |
| 4 s | 0.890 | 0.894 | 0.887 | 0.884 |
| 8 s | 0.889 | 0.892 | 0.889 | 0.880 |
| Unlimited | 0.889 | 0.890 | 0.889 | 0.891 |

- **After a 2 s pause,** 8 s beats 4 s by 0.002, in 5 of 8 clips. That is no more than changing the noise seed does.
- **Drop-outs are rare at every setting:** under 1% of the loud frames fall more than 10 dB.

### First check: one clip, 12 cases

Two of its three voice heights were made by a tool.

| History | Speech, no pause | After a 2 s pause | After an 8 s pause |
| --- | --- | --- | --- |
| 2 s | 0.846 | 0.846 | 0.839 |
| 4 s | 0.856 | 0.839 | 0.833 |
| 8 s | 0.857 | 0.854 | 0.818 |
| Unlimited | 0.857 | 0.854 | 0.853 |

### Limits

- All eight clips are read aloud in Japanese, not real conversation. Nobody has listened to 4 s against 8 s on speech.

## D39: Silence in the attention memory

- **Date:** 2026-12-13
- **Decision:** keep the reference like the trainer. Skipping silence is a **low-priority option for Phase 5**, because the effect can be measured but not heard.
- **Heard by ear** in `13` (8 s) and `14` (unlimited), which hold speech, an 8 s pause, and speech: the speech after the pause is clear in both, with good syllables. They sound the same or very close. So the drop after a long pause is not audible.
- **The cause:** long silence fills the attention memory and pushes the speech out.
- **If we do it,** the hard part is telling silence from quiet speech.

### Wider check: eight clips, 32 cases, 8 s of history

| Before the speech | Sound match | Frames with a poor match (below 0.5) | Frames more than 10 dB too quiet |
| --- | --- | --- | --- |
| Talk, no pause | 0.889 | 0.6% | 0.8% |
| Talk, 2 s pause | 0.889 | 0.6% | 0.7% |
| Talk, 8 s pause | 0.880 | 0.7% | 0.4% |
| Talk, 8 s pause with quiet room noise | 0.881 | 1.0% | 0.5% |
| Nothing at all | 0.889 | 0.6% | 0.9% |
| Talk, 8 s pause, attention skips the silence | 0.888 | 0.6% | 0.8% |

- **The effect is real but small.** The long pause lowers the match by 0.009, in 7 of 8 clips. The first check, on the clip that was listened to, showed a bigger drop: 0.857 to 0.818.
- **Skipping silence still fixes most of it.**
- **A cold start does no harm to speech.**
- **On the sung scale** the effect was drop-outs: 1385 ms with nothing before it, and 3095 ms after 8 s of silence.

## D40: A stream starts as if 60 ms of silence came first

- **Date:** 2026-12-13
- **Decision:** every stream starts with 6 silent frames (`SILENT_START_FRAMES`). `convert(..., silent_start=True)` does the same offline, so tests compare from the first frame on.
- **The problem it solves:** the trainer fills the missing start of its energy and pitch by mirroring later frames. A live stream does not have those yet (D20).
- **Why 6:** the mirror copies pitch frame 2, which needs 5.25 frames of audio. With 6 silent frames, all of that is silence, so it is known in advance.
- **It adds nothing to `engine.latency`.** The silent frames run inside `start()`, before any audio arrives. A test checks that each sample still changes the output of the same chunk that brings it. Another checks that the converted speech does not move in time.
- **On real speech:** we cut all eight clips to start in the middle of a word. The first 200 ms matched the input about as well with the silent start (0.870) as with the mirror (0.876).
- **The default of `convert()` stays the trainer's,** so the golden files did not change.
- **For step 7:** the vocoder must run on the silent frames too, and its noise and starting phase count from the first silent frame, as `convert()` does.
- **For step 8 and Phase 5:** check the delay again on the whole chain and on `engine.latency`.

## D41: Joining the features

- **Date:** 2026-12-13
- **Decision:** speaker, pitch shift, and formant shift are fixed for each stream. Changing them live comes in Phase 5.
- **Decision:** silent frames get no special handling, as in the trainer.
- **Formant shift** takes the 9 steps the model learned: -2 to +2 semitones, 0.5 apart. Anything else raises a clear error. The trainer would round it, or crash.
- **Pitch shift** is rounded to 1/8 of a semitone, as in the trainer. The result stays between 55.4 Hz and 1387 Hz, the limits of the model.
- **The strength of each phone frame is evened out before joining.** The trainer does this, and our notes had missed it. Loudness then reaches the vocoder only through the energy.
- **The vocoder's pitch in Hz is not moved by 2 frames,** unlike the pitch inside the joined features. The vocoder's first stage is 2 frames late, so the two meet there.
- **Pitch in Hz is compared with the float32 tolerance,** because 8 of the 447 possible values round by one last digit, depending on how many are computed together. The pitch numbers behind them must be identical.
- **Replaced by D43:** the last digit added up in the vocoder over time. Streaming now uses a table, so the Hz must be identical too.

## D42: A live listening demo at the end of Phase 2

- **Date:** 2026-12-13
- **Decision:** right after step 8, add `tools/live_demo.py`. It streams the microphone through the streaming reference to the speakers, for listening only.
- **It never ships.** It uses PyTorch, so it stays in `tools/`. The sample app that ships is still `examples/dareda_demo.py` (Phase 7).
- **It must report speed:** whether it keeps up in real time, and if not, how far behind it falls.
- **No speed promise:** the reference is written to be correct, not fast. Speed is Phase 6's job, on the real engine.
- **To ask in step 9:** it needs a package for the microphone and speakers, such as `sounddevice`. That would be a dev-only dependency.
- **When it stops, it sends the silence of D48,** so the last sound is heard.
- **Show the microphone level.** The first recording of a developer's voice peaked at only -48 dB, and it converted to rumble. The second peaked at -27 dB, and it converted well.

## D43: Deliberate change, a fixed table of pitches

- **Date:** 2026-12-13
- **Decision:** streaming takes each pitch in Hz from a fixed table of the model's 447 pitches (`PITCH_TABLE` in `reference/torch_ref/pitch.py`).
- **What the trainer does:** it works out the Hz again for every frame. The last digit then depends on how many frames are computed together.
- **Why that matters:** the vocoder adds the pitch up over time, so a tiny difference is never forgotten. On the 9-second clip it used 47% of the float32 limit. A longer stream could fail.
- **Offline:** `convert()` uses the table only with `silent_start=True`. Its default stays the trainer's, so the golden files did not change.
- **Tested:** all 447 pitches are identical at every chunk size, with pitch shifts of 0, +12, -12, and 0.3 semitones. A 69-second stream matches as well in its last third as in its first.
- **Proof that it was needed:** without the table, that same stream misses the float32 limit by about 52 times.
- **Our other deliberate changes** to the trainer's behavior are D10 and D34.

## D44: One output sample is held back

- **Date:** 2026-12-13
- **Decision:** the vocoder holds back 1 output sample (0.04 ms).
- **Why:** a pitch mark is where the pitch cycle wraps. If it falls on the last sample of a frame, only the next frame's pitch shows it. Waiting a whole frame would cost 10 ms. Guessing would not always match the trainer.
- **The vocoder's delay is exactly 601 output samples:** 480 for its first stage, 120 for its final filter, and 1 held back. That is 25.04 ms. It never changes.
- **`engine.latency` must count all of it.** A test checks the delay to the sample. It shows that 1 sample is needed, and that 1 is enough.
- **For step 8:** add the 2.5 ms of the features before it, and check the total.

## D45: The final filter is tested in float64

- **Date:** 2026-12-13
- **Decision:** the trainer turns its signals into float32 before its final filter. The float64 test lifts that, in the test only. No trainer file is edited.
- **Why:** in float32, rounding could hide a small logic mistake. Now the 1e-9 limit covers the whole vocoder.

## D46: Open item, a slight robotic tone

- **Date:** 2026-12-13
- **Low priority.**
- **Heard by ear** on a developer's own voice, in files 16, 17, 19, and 20. All four are good, understandable speech in a different voice, with a slight robotic tone.
- **It comes from the model, not from our streaming code.** Those files came from the offline reference, which matches the trainer. The one difference in sound is D10, the dropout we turn off.
- **Recording level:** 24 dB louder made no noticeable difference on the second recording.
- **To do when there is a trained voice model:** listen again. If it is easy, compare by ear with the official Beatrice VST on the same recording.

## D47: The whole chain is 661 output samples late

- **Date:** 2026-12-13
- **Decision:** keep the exact delay, 661 output samples at 24 kHz (27.54 ms). Don't pad it to a round number. At 48 kHz it is exactly 1,322 samples.
- **What is in it:**

| Part | Output samples | Time |
| --- | --- | --- |
| Features | 60 | 2.5 ms |
| Vocoder, first stage | 480 | 20 ms |
| Vocoder, final filter | 120 | 5 ms |
| Held-back sample (D44) | 1 | 0.04 ms |
| **Total** | **661** | **27.54 ms** |

- **How we get it:** the model's frames start 40 samples before the host's chunks. A frame needs 40 samples from after its end, so now every chunk ends with exactly the last sample a frame needs.
- **Mistake found by the test:** the first version lined the frames up with the chunks. Each result then waited for the next chunk, and the real delay was 841 samples (35.04 ms). Our early measurement had missed this wait, because it cut the chunks at 40 samples into a frame.
- **What it changes:** streaming equals offline conversion of the same audio with 40 silent samples in front. Where the frames start is arbitrary in a live stream.
- **It replaces the 120 silent samples of D32 for the whole chain.** `start()` runs one whole silent chunk instead: those 120, plus these 40. The parts still work as D32 says.
- **For Phase 5:** `engine.latency` is the total delay the host sees. It runs from an input sample going in to its converted sample coming out, at the host's sample rate. The host syncs video to that one number. It must include:
    - these 661 samples,
    - the wait to fill a frame,
    - the sample-rate converter.
- **Test it end to end in Phase 5,** to the sample, the same way as here.

## D48: The caller sends silence to end a stream

- **Date:** 2026-12-13
- **Decision:** there is no `finish()` method. When the input stops, the last 27.54 ms of sound is still inside. The caller sends silence to push it out.
- **How much:** `flush_samples`, which is 480 input samples (30 ms). That is the delay, rounded up to whole frames. If the audio ends in the middle of a frame, fill that frame with silence first.
- **Our tools do it automatically,** so nobody has to remember:
    - `stream_clip()` and `tools/convert.py --streaming` add the silence and cut off the delay. The output lines up with the input, and nothing is missing.
    - The live demo (step 9) must do it when it stops.
- **For Phase 5:** the engine's delay will be longer than 661, so it needs more silence. Document that number next to `engine.latency`.

## D49: Weights are prepared once, before the stream starts

- **Date:** 2026-12-14
- **Decision:** our streaming code works out each layer's final weights once, at the start. The trainer copy is not edited.
- **What the trainer does:** some of its layers even out their weights again on every call. The weights never change, so the result is always the same. In 10 ms chunks, that took about half of the time.
- **Two permanent tests:** the output is identical to the last bit with the trainer's own layers put back. And no weights are prepared while a stream runs.
- **The shipped engine** never has this waste. The trainer's `dump()` already writes the prepared weights.

## D50: How the live demo works

- **Date:** 2026-12-14
- **Decision:** `tools/live_demo.py` converts 40 ms at a time. `--chunk-ms` changes it.
- **This is a choice for the slow reference only.** The shipped engine's chunk size is still decided in Phases 5 and 6, and the target stays small.
- **Speed of the reference,** on one CPU thread, with 8 s of history. *RTF* is processing time divided by audio length:

| Chunk | RTF before D49 | RTF now |
| --- | --- | --- |
| 10 ms | 4.11 | 1.80 |
| 20 ms | 2.30 | 1.07 |
| 30 ms | 1.60 | 0.69 |
| 40 ms | 1.18 | 0.62 |
| 100 ms | 0.60 | 0.33 |

- **Decision:** when it falls behind, it drops the oldest audio that waits to be converted. It never drops converted audio. So the converter hears a sound with a short skip, and its memory stays in one line.
- **When it drops:** once it is a whole chunk later than planned. Sound cards deliver in bursts, so less than that is normal.
- **The planned delay** is one chunk, plus the time to convert it, plus 20 ms of safety. The demo measures its own speed at the start, and prints the expected total.
- **The loop is tested without a sound card.** It lives in `reference/torch_ref/live.py`, and the tests give it a fake one with a fake clock.
- **`sounddevice` is a dev-only package.** A test checks that `dareda` never needs it.

## D51: A desktop app, apart from the engine

- **Date:** 2026-12-14
- **Decision:** Dareda runs with or without a window, like Beatrice 2. The app has a menu of voices, sliders, device pickers, and level meters.
- **The `dareda` package stays headless.** It has no window code and no window packages, because the host app imports it as a library. The app is built on `dareda.Engine`, in its own folder.
- **It must work fully offline** from the USB folder.
- **When:** a new phase after Phase 5. It is called 5b, so that older notes about Phases 6 and 7 stay right.
- **Open: which toolkit.** Tkinter is recommended, because it comes with Python and adds nothing to the folder. `PLAN.md` compares it with PySide6 and a local web page. To be decided when Phase 5b starts.
- **Phase 3 reads what the menu shows:** each voice's name, description, and picture, if they exist. The trainer writes them to `beatrice_paraphernalia_<name>.toml`. It fills in the same empty description and picture for every voice, until someone edits the file.
- **For Phase 7:** the app's packages, such as `sounddevice`, would then ship. Each one must be on the list in [LICENSE_REVIEW.md](../LICENSE_REVIEW.md) first.

## D52: Open item, light pops in the live demo

- **Date:** 2026-12-14
- **Heard by ear** on a headset, with speaker 0: very slight pops and stutters, like light static on a phone call. That run was before the demo saved its summary, so we don't know its late and dropped chunks.
- **Our test of the live path:** an earlier recording went through the demo loop and a real sound card for 19 seconds, with the headset muted. Nothing was late, dropped, or lost. The output equals `StreamingConverter` without a sound card, to the last bit.
- **`convert()` gives the same sound offline.** On that recording, the largest difference from streaming is 1.2e-7. So if the pops are in the model's output, they are offline too.
- **Likely cause, not proven:** the model's pitch is unsteady where nobody speaks clearly. In the quiet half of that recording, it jumped by more than 3 semitones 28 times in about 3 seconds. Each jump moves the pulses of the voice.
- **Needs a fresh recording.** The two live recordings of 2026-12-14 were removed on purpose. The check needs a new live recording, made with `--record`.
- **How to settle it:** run the demo with `--record`. Listen to the saved `output` and `offline` files, and read the summary.

| Summary | Pops in the `offline` file? | Then the cause is |
| --- | --- | --- |
| Late, dropped, or lost sound | No | Speed or the sound card |
| All zero | Yes | The model |
| All zero | No | The headset or Windows, after our output |

## D53: A repo that a newcomer can find their way in

- **Date:** 2026-12-14
- **Why:** friends reviewed the repo and found it hard to navigate. The README sent a newcomer through about 14,500 words, most of it history.
- **Decision:** history moves to `docs/history/`. Nothing is deleted.
    - `DECISIONS.md` has one line for each decision, plus the open items. The details go into this file.
    - `PLAN.md` has only what comes next. The finished phases are in `PHASES_0_TO_2.md`.
    - The README is for users. `DEVELOPING.md` is for developers.
- **D numbers never change,** because code comments cite them. A test checks that every number is in both lists, and that every cited number exists.
- **A test checks every path and link** in every current doc. The history is left out, because its paths are from the time of writing.

## D54: Dev and prod, and a second user

- **Date:** 2026-12-14
- **The second user:** a friend's Python app swaps faces in recorded music videos. It wants to `import dareda` to swap the voices too.
- **Decision:** the repo is dev: the tests, the PyTorch reference, the trainer copy, the tools, and the live demo. The `dareda` package is prod: other apps install it with pip.
- **Why strict rules for prod:** `dareda` runs inside other people's apps. So it never changes global settings (thread counts, PyTorch or ONNX Runtime global flags, logging setup), never prints, and never opens sound devices.
- **The reference is different on purpose.** Its `convert()` changes global settings so that tests repeat exactly (D17). The engine must not copy that.

## D55: One call for recorded media

- **Date:** 2026-12-14
- **Decision:** Phase 5 also adds `dareda.convert_file(input, output, voice=...)`.
- **It must** take common sample rates, and line the output up with the input by shifting out the fixed delay. Then a video app can put the sound straight back under the picture.
- **To settle in Phase 5:** which file types it reads. The engine has no package for audio files.

## D56: Open item, ONNX Runtime variants

- **Date:** 2026-12-14
- **The problem:** host apps often already use `onnxruntime-gpu` or `onnxruntime-directml`. They install into the same folder as `onnxruntime`, so two of them together break both (D12).
- **Decision:** plan install options instead of one fixed dependency.
- **Options:** `dareda[cpu]`, `dareda[gpu]`, and `dareda[directml]`, or a check at import time with a clear error.
- **Decide in Phase 5 or 7,** and test `dareda` with each variant.
- **Then also change** the test that pins the run-time dependencies, and the offline install folder of D3.

## D57: Open item, how others get Dareda

- **Date:** 2026-12-14
- **Options:** a wheel file, installing from the private GitHub repo, or a package index.
- **Decide in Phase 7.** Publishing anywhere public waits for the license review (D9).

## D58: Exhaustive tests

- **Date:** 2026-12-14
- **Why:** five slow tests ran every chunk size in both number types. That was 130 tests and about 214 seconds, on every full run.
- **Decision:** keep them all, but mark most as `exhaustive`. The quick and the full runs skip them. The push run (`tools/run_tests.py push`) has them.
- **What every run keeps:** random sizes in float64 and float32, and 1-frame chunks in float64. For the stacks, only the speech clip. The whole-chain test keeps every size.
- **Proof that nothing is lost:** six wrong changes in the streaming code were caught by the full set before, and by the everyday set after.
- **Also removed:** a duplicate join setting, the trainer version text test, and the "settings of zero" test. A dependency rule replaced the sound card test.

## D59: The float16 golden reference

- **Date:** 2026-12-14
- **Fact:** the trainer rounds every exported model to float16, after merging (export code, around line 4,430). Speaker codebooks are float16 already.
- **Decision:** the PyTorch model, merged and rounded to float16 the same way, is the golden reference for loaded models. Phase 4 is checked against it.
- **Float16 against the original float32 model is a measurement, not a pass or fail test.** It runs on the five fixture clips, and reports the worst-case error and SNR of each. A limit is decided from those numbers, if one is needed at all.
- **Changed the same day: choice A.** The trainer rounds twice. Its dump scales the query and key of self-attention by 1/sqrt(sqrt(head_channels)), and rounds them to float16 again. That double rounding is what the file holds, and what the engine will run. So the golden includes it.
    - **Built from the trainer's model, never from the file.**
    - **The second rounding comes from the trainer's own dump code,** not from our copy of its rule. A mistake in a copy could make the golden agree with our mistake.
    - **The match is exact,** bit for bit in float32, on all five fixture clips. Phase 4 is held to this exact golden too.
- **Measured, the gap from the plain golden** (merged and rounded once): 4.2e-5 to 1.3e-4 of the peak, SNR 86 to 90 dB, on the five fixture clips. It is the same in float64, so it comes from the weights, not from the arithmetic.

## D60: Where the loader lives

- **Date:** 2026-12-14
- **Decision:** the loader of the trainer's model folder is in `src/dareda/`. It uses only NumPy and `tomllib`, and it follows the prod rules.
- **Why:** it needs no PyTorch, and Phase 4 needs it. `dareda` still never imports the reference.

## D61: Training assets

- **Date:** 2026-12-14
- **Fact:** training also needs the trainer's `assets/ir`, `assets/noise`, and `assets/test` folders.
- **Decision:** `tools/fetch_models.py --training` downloads them. It is opt-in and dev-only, and it checks each file's hash.
- **Before adding it:** show the download sizes first.

## D62: The tiny-train test

- **Date:** 2026-12-14
- **Decision:** training runs on CPU in tests. The tiny-train test is `exhaustive`, and its run time is reported.
- **It checks by numbers:** the trained folder loads, converts a clip, and gives the right length, with no NaN or Inf, and not silence.
- **Listening is separate.** When it is time, tell the developer plainly to listen, and which files.

## D63: Dareda is its own engine

- **Date:** 2026-12-14
- **Decision:** Dareda is its own real-time engine, not a copy of Beatrice 2. Our code is named by what it does.
    - `reference/beatrice_ref/` became `reference/torch_ref/`, our PyTorch reference.
    - The name of the loaded trainer module became `trainer_upstream`.
- **Kept as they are:** everything in `reference/upstream/`, the license files and their names, and the trainer's own names. Those are the `beatrice_trainer` package, the files and folders it writes, TOML keys, and URLs. Our loader must read them exactly.
- **Docs mention Beatrice 2 only** as the trainer that makes the voice models, the source of the upstream copy, and credit to its authors.

## D64: One shared ConvNeXt stack layout

- **Date:** 2026-12-15
- **Decision:** `convnext_stack_layout()` in `src/dareda/model_folder.py` lists the arrays of one ConvNeXt stack. The phone extractor and the pitch estimator both use it.
- **Differences are parameters.** In the file, the only difference is self-attention: `attention_heads`, 0 for none. The pitch estimator's pre- and post-scale folds change no shapes. So they are a parameter of the reference builder (`undo_folds(stack, scaled=...)`), not of the layout.
- **Pulled out first,** with step 1's tests passing unchanged.

## D65: Output checks compare raw outputs

- **Date:** 2026-12-15
- **Decision:** the pitch estimator's check compares its raw logits, before a bin is picked. A small logit error could flip which bin wins, so this is the stronger test.
- **Exact where the math allows.** Without attention, the trainer rounds nothing a second time. So the pitch estimator matches the plain float16 golden (D59) bit for bit, as predicted.

## D66: Pytest results are never piped

- **Date:** 2026-12-15
- **Why:** a full run piped into `tail` gave `tail`'s exit code, and its output file held no pass count. A commit went ahead without a shown result.
- **Decision:** never pipe pytest into another command when its result matters. Save its output to a file, and check pytest's own exit code before committing. `tools/run_tests.py` does both, so it is used before a commit. The rule is in CLAUDE.md's testing rules.

## D67: Merged weight-standardized layers run as plain layers

- **Date:** 2026-12-15
- **Found:** the vocoder has 18 weight-standardized layers. The trainer's `merge_weights()` writes each standardized weight in place, with its gain and any output scale folded in. But the layer's `forward()` still standardizes its weight again. That undoes the gain and the folded scales, such as the aperiodicity scale of 0.005.
- **Measured** on the five fixture clips, in float32, against the unmerged model:

| Merged model run | Largest error | SNR |
| --- | --- | --- |
| With the trainer's `forward()` as it is | NaN on four clips, 4e30 of the peak on one | Not a number |
| With these layers run plain | 2e-6 to 1e-5 of the peak | 115 to 122 dB |

- **Decision:** the file means plain layers. The golden (D59) runs them plain, and so will the engine. The reference builder does it in `run_weight_standardized_layers_plain()`. The golden does it on its own, in the test.

## Notes for a possible future singing project

**Low priority until Phase 7 is done,** then higher, because of the music videos (D54). Singing is not a goal of Dareda (D37). These notes keep what we learned. New decisions go above this section.

### High notes drop out (from D21)

- **Heard by ear:** on the sung scale, notes cut in and out from about note 10 or 11.
- **If a voice model is ever trained for singing:** its training audio should include high singing.

A drop-out here means the sound falls more than 6 dB below its loudest point inside one steady note. The input clip varies by less than 1 dB.

| Speaker | First drop-out | Other notes with drop-outs | Steady again |
| --- | --- | --- | --- |
| 0 | Note 10, 277 Hz, 16 dB deep | 11, 12, 13, and 16 to 22 | 14 and 15 |
| 100 | Note 11, 294 Hz, 8 dB deep and 10 ms long | 21 and 22 (831 and 880 Hz) | 12 to 20 |

- **Not clipping:** the loudest peak is 0.50 for speaker 0 and 0.75 for speaker 100, out of 1.
- **Not a pitch error:** the vocoder got the right pitch in every frame checked.
- **Not flicker into noise:** the tone stays at least 18 dB above the noise.

#### The cause

- The vocoder can sing high. Given a low "ah" and told to sing each note, it stays within 3 dB on all 22 notes.
- The trouble starts with high-pitched audio going in. The biggest part is the *speaker codebook*: it replaces each speech sound with the average of the 4 closest sounds stored for the target voice.
- With the codebook off, speaker 0 stays within 4 dB up to note 20. Notes 21 and 22 still vary by 8 and 16 dB. Steady loudness is not clean sound, though: see D24.
- The codebook is not the whole story. Other mixes of low and high features also caused drop-outs.

#### Why training audio should help

- The trainer builds each codebook from that speaker's own training audio. High singing there puts high sung sounds in the codebook.
- **Not tested:** we have no trained model yet. The phone extractor is frozen during training, so training cannot fix a weakness in that part.

#### Limits of this test

- The scale is a generated "ah", not a person. Real speech raised in pitch did better: the share of loud moments with a drop of more than 10 dB went from about 1% to about 5%.

#### Added later: history matters too

The scale also drops out more because it starts with nothing before it. After 5.6 s of speech, speaker 0's drop-outs fall from 1385 ms to 250 ms. See D30 and D31.

### Clicks and buzz with the codebook off (from D24)

- **Heard by ear in `09_sung_scale_codebook_off`:** faint clicks throughout. Notes get fainter and buzz a little from about note 15 or 16. Note 22 (880 Hz) cuts out.
- **So** turning the codebook off is not a clean fix.

#### Clicks

- There are no sudden sample-to-sample jumps in `09` or in `05_sung_scale_converted`.
- Both have short bursts above 4 kHz, about 1 ms long: 10 in `09` and 8 in `05`. The input has none.
- Five of them fall at the same moments in both files, at the start of notes 4 to 8. So those are in `05` too, and not caused by the codebook. The drop-outs don't hide them, because they come before note 10.
- The other five in `09` are in notes 5 to 10 and are not in `05`.
- **Open:** we found none after note 10, but clicks are heard throughout. These bursts may not be all of what is heard.

#### Buzz

*Off-pitch energy* is sound that is not at the note or its overtones. It is measured against the whole note, so closer to 0 is noisier.

| Notes in `09` | Off-pitch energy | Loudness compared with the input |
| --- | --- | --- |
| 10 to 13 (277 to 370 Hz) | -39 to -43 dB | 1 to 2 dB quieter |
| 14 and 15 (415 and 440 Hz) | -31 and -29 dB | 1 to 2 dB quieter |
| 16 (494 Hz) | -22 dB | 2 dB quieter |
| 17 to 21 (554 to 831 Hz) | -26 to -31 dB | 3 to 7 dB quieter |
| 22 (880 Hz) | -14 dB | 9 dB quieter |

- The buzz is real. It rises by about 10 dB at notes 14 and 15 and is strongest at notes 16 and 22.
- Notes 18 and 19 also have stronger overtones than the input, which sounds harsher.
- **Open:** which part of the model adds it.

### A codebook strength setting (from D25)

- **Idea:** a setting from 0 (codebook off) to 1 (full), so a host can trade some voice likeness for steadier high notes.
- **To check first:** whether the trainer's math allows blending the codebook output with the original sound features.
- **First look at the code, not tested:** both have the same shape, so a blend is possible. They have different sizes (the codebook's are scaled to length 1), so the originals would need the same scaling first.
- **Known limit:** off is not clean (D24), so a middle value may not be clean either. Listen before adding it.

### Warm start (from D31)

- **Idea:** preload the attention memory with a few seconds of stored speech, so a song never starts cold.
- **Why:** on the sung scale, high notes drop out less when speech comes first (D30). Speech itself loses little from a cold start (D39).
- **Test it on real singing,** not only on the generated scale.
- **To settle then:** whose speech to store, how many seconds, and what `reset()` does.
