# Phases 0 to 2: the finished part of the plan

> **History.** Paths and file names here are from the time of writing, and may have moved since.

## BLUF

This is the detailed plan for the three phases that are built. The plan for what comes next is in [PLAN.md](../PLAN.md).

## Outline

- **Phase 0:** set up the project.
- **Phase 1:** convert one file offline.
- **Phase 2:** convert in small chunks, live.

## Phase 0: Set up, decide the big three

We set up the project and make the decisions that shape everything else. The engine language is already decided: Python, using NumPy and ONNX Runtime, so every developer on the team can read and change it.

### What we build, and why

- **The repo and folders.** A clear layout, so every later file has a home.
- **An untouched copy of the trainer.** Kept read-only, so we can always compare against the original. We record its commit and a fingerprint (a *hash*: a short code that changes if even one byte of the file changes).
- **A license list.** [LICENSE_REVIEW.md](../LICENSE_REVIEW.md) lists what a person has to check. It draws no conclusions.
- **DECISIONS.md.** A log of each choice and why. Future you, and future Claude sessions, read it instead of re-deciding.

### How we test it, and why that proves it works

- **A smoke test.** A *smoke test* is a tiny test that just proves the setup runs. It imports the trainer code and builds the model.
- **A hash check.** It confirms our copy is the exact file we read.
- **Why this proves it:** if the import works and the hash matches, we are building on the exact code we studied.

### What you should understand by the end

- Which files the engine needs at run time: the phone extractor, the pitch estimator, and your speaker model.
- Which files are for training only: noise clips, room-echo clips, and the base checkpoint.
- Why PyTorch is on your dev machine but never in the shipped package.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Engine language | **Decided: Python** | NumPy and ONNX Runtime at run time | The host app is Python, and the team knows Python. PyTorch stays on the dev machine as the judge and the ONNX exporter. |
| Packaging | A release folder with a wheelhouse · bundled Python · installer | A release folder with a wheelhouse | The other machine installs with no internet: `pip install --no-index --find-links wheels dareda`. |
| Host doorway | Python class · C library · local socket | Python class: `dareda.Engine` | The host app is Python, so a class is the simplest doorway. A C library or socket can be added later if a non-Python app needs one. |
| Python versions | One version · a small range | Decided: 3.11, 3.12, and 3.13 (D2) | NumPy and ONNX Runtime install files are built per Python version, so the wheelhouse must match the host app's Python. |

Terms in that table:

- *NumPy* is the standard Python library for fast math on arrays of numbers.
- *ONNX Runtime* is a small, fast engine that runs neural networks saved in a standard file format, the ONNX format.
- A *wheelhouse* is a folder of pre-downloaded Python install files, called *wheels*.
- *Backup plan:* if a part won't convert to ONNX cleanly, we write that part directly in NumPy.

## Phase 1: Convert one file offline

We run the trainer's own conversion on one file and make it repeatable. This becomes the golden reference for every later test.

### What we build, and why

- **A convert script.** A WAV file goes in, converted audio comes out. It calls `ConverterNetwork.forward()` from the trainer.
- **Our copy of the two random functions.** The vocoder's `overlap_add` (random starting phase) and `generate_noise` (random noise). Our copies take the noise as an input instead of making it themselves.
- **A noise-by-position generator.** A small random number generator that gives sample N the same value every time. We write it so Python and the engine can produce identical noise.
- **Why:** every later test needs one trusted, repeatable output.

### How we test it, and why that proves it works

- **Repeat test.** Same input and same seed give the identical output twice. A *seed* is the starting number for a random generator; the same seed gives the same "random" numbers. Proves the output is repeatable.
- **No-change test.** Our copied functions, fed the same random numbers, match the untouched trainer exactly. Proves our rewrite changed nothing.
- **Length test.** Output length equals input samples ÷ 160 × 240. Proves the framing is right.
- **Listening check.** You hear the voice change.

### What you should understand by the end

- The data path: 16 kHz audio → phone features and pitch → converter → vocoder → 24 kHz audio.
- What a *frame* is: one 10 ms slice of sound. That is 160 input samples, or 240 output samples.
- Exactly where the randomness lives, and how we pinned it down.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Test clips | Any audio · a planned set | Five short clips: speech, a low voice, a wide pitch-range clip (a sung scale), silence then a voice, and speech with a pause | Speech is the real use. The scale tests pitch far outside normal speech. The other two test the start of a stream and a pause in a conversation. |
| Noise generator | PyTorch's random generator · our own small generator | Our own small generator | NumPy can't reproduce PyTorch's generator. Ours gives identical noise in the PyTorch reference and the NumPy engine. |
| Speaker for testing | Any speaker in the base model | One speaker, fixed for all tests | One fixed speaker keeps test results comparable. |

## Phase 2: Convert in small chunks, in Python

We teach each part of the model to work on small chunks of audio while remembering what came before. This is the hardest phase and the heart of the project.

### What we build, and why

- **State for each part.** *State* is the small memory a part keeps between chunks: its last few inputs, a running phase, recent attention history, or the unfinished tail of its output.
- **Built bottom up.** In order: causal convolution, then ConvNeXt block, attention, phone extractor, pitch estimator, feature alignment, and last the vocoder.
- **Then the whole chain.** Chunks go in, chunks come out.
- **Last, a live listening demo (step 9, D42).** `tools/live_demo.py` sends the microphone through the streaming reference to the speakers. It is dev-only and never ships. We report whether it keeps up in real time, and if not, how far behind it falls.
- **Why Python first:** each answer can be checked against the offline code right away, before we port anything.

Terms:

- *Causal* means the model only uses past and present sound, plus a few milliseconds of *lookahead* (a short peek ahead).
- A *convolution* is a small sliding filter that mixes each moment with its neighbors.
- *Attention* lets the model look back over earlier moments and pick what matters.

### How we test it, and why that proves it works

- **Main test.** For the same input and the same noise, streaming output in chunks matches offline output within a tiny *tolerance* (the allowed difference).
- **Many chunk sizes.** 1, 2, 3, and 7 frames, plus random sizes. Proves the state is carried correctly no matter how the audio is cut.
- **Exact math first.** We run the test first in high precision (float64) on the CPU, with a tolerance near 0.000000001. That proves the logic is exact. Then we run it in normal precision (float32), with a tolerance near 0.0001 of the loudest sample. That proves normal precision is good enough.
- **One test per part.** Each streaming part is tested against its offline twin before parts are joined.
- **Edges.** The offline code pads the start of the audio in a special way (reflect padding). Both start with 60 ms of silence, so the padding only copies silence (D40). At the end, we only compare frames that streaming has finished.

### What you should understand by the end

- What state each part needs, and why.
- The *lookahead budget*: about 2.5 ms for features, 20 ms in the vocoder's first stage, and 5 ms in its final filter. Together these set the engine's built-in delay.
- Why attention needs a limit when audio never ends.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Attention window | 1 s · 2 s · 4 s · 8 s of history | Decided: 8 s (D38) | The phone extractor's attention looks at all past audio. Streaming can't keep endless history. The offline reference can use the same limit, so tests stay fair. |
| Start of stream | Copy the reflect padding · skip the first frames · start with silence | Decided: start as if 60 ms of silence came first (D40) | Keeps the tests strict from sample one, and adds no delay. |
| Internal block size | 10 ms · 40 ms | 10 ms | Lowest delay. The attention groups frames in fours, but we can track that without waiting for four frames. |
| Exact tolerance numbers | Values above · stricter · looser | Values above, written into DECISIONS.md | A tolerance is a promise. It should be chosen once, on purpose, and never loosened just to pass a test. |
