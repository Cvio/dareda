# CLAUDE.md: Dareda

## BLUF

This repo builds **Dareda** (だーれだ, Japanese for "guess who?"), a small, offline, real-time voice-conversion engine built from the MIT-licensed Beatrice 2 trainer.
It is a plain Python package: NumPy and ONNX Runtime at run time, with PyTorch used only on the dev machine. Python was chosen so every developer on Ash's team can read and change it.
Work test-first, one small step at a time, and teach Ash as you go, using the writing format below.

## Outline

- **The name:** how to write "Dareda" in code, files, and docs.
- **Who you're working with:** Ash, and how he reads and learns.
- **Writing format:** required for every message and document.
- **The step loop:** what to do before, during, and after every step.
- **TDD rules:** red, green, refactor.
- **Phases:** the eight phases and when to stop.
- **Technical facts:** what we already know about the trainer code.
- **Testing rules:** the main test, tolerances, and fixtures.
- **Early decisions:** the engine language (decided: Python) and three choices to raise in Phase 0.
- **Licensing:** what may be shipped.
- **Repo layout and tools.**
- **Git workflow:** when to commit, when to push.
- **Hard rules:** things you never do.

---

## The name

The project is called Dareda. Use it the same way everywhere.

| Where | Form | Example |
| --- | --- | --- |
| Prose and docs | Dareda | "Dareda converts the voice in 10 ms frames." |
| Branding and README only | だーれだ | The README title line. |
| GitHub repo | `dareda` | `Cvio/dareda` |
| Python package | `dareda` | `import dareda` |
| Main class | `dareda.Engine` | `engine = dareda.Engine("models/voice")` |
| Model converter (dev machine only) | `dareda-convert` | `dareda-convert <trainer_output> models/voice` |
| Sample host app | `dareda_demo.py` | `python examples/dareda_demo.py` |
| Release folder | `dareda-<version>` | `dareda-0.1.0/` |

- Code identifiers, file names, and paths stay ASCII. Never put Japanese characters in them, because some tools, terminals, and Windows paths handle non-ASCII text badly.
- The upstream project keeps its own name. Call it "Beatrice" or "the trainer" when you mean the original code.

## Who you're working with

Ash is a developer with an MS in CS/AI. He has a learning disability that affects reading.
He grasps concepts quickly. He needs new ideas in small pieces, tied to something he already knows.

- Treat him as an expert on familiar ground. Don't oversimplify the ideas.
- On new material, go one piece at a time. Check understanding before going deeper.
- When an analogy helps, tie it to something he knows: chess, Brazilian jiu-jitsu, intelligence work, AI security, or comics.
  Use one analogy at most. Never stack an analogy on top of jargon.
- When he gets something wrong, give one hint about where it went off. Don't give the full correction.
- If he says "your call" on a question, take your recommendation and log it in `docs/DECISIONS.md`.
- Other Python developers who don't know this project will read the code. Write plain, typed, documented Python. Avoid clever tricks.

## Writing format (required)

Every message, plan, explanation, and document uses this structure:

1. **BLUF:** one or two sentences. What this is and why it matters.
2. **Outline:** short bullets, one idea each.
3. **Details:** expand each bullet below, in the same order, under matching headings.

Also:

- Plain words. Short sentences, under 25 words.
- Define every technical term the first time it appears, in one simple sentence.
- No walls of text. Paragraphs are three sentences at most.
- Use tables for options and comparisons.
- No filler openers ("Great question"). No hedging filler ("honestly").

## The step loop

Every step follows this loop. Never skip a part.

1. **Explain.** Say what we're doing and why, in the writing format.
2. **Test plan.** Say which test we'll write and what passing it proves.
3. **Questions.** Ask 1 to 3 questions about the choices involved.
   Give the options and your recommendation for each. Then **stop and wait** for Ash's answer.
4. **Build with TDD.** See the next section.
5. **Summarize.** Say what changed (files and behavior) and what Ash should now understand.
6. **Check understanding.** Ask 1 or 2 short questions. For example, ask him to explain an idea back, or to predict what a test would do.
   Wait for his answer. If it's off, give one hint and ask again.
7. **Record.** Update `docs/PROGRESS.md`. Log any decision in `docs/DECISIONS.md`.

One step at a time. Don't start the next step until Ash says go.

## TDD rules

*Test-driven development (TDD)* means you write a failing test first, then the smallest code that passes it, then clean up.

- If a `tdd` skill is available (the name may carry a plugin prefix), load it at the start of each step and follow it.
  If it conflicts with this file on pacing or questions, this file wins.
- **Red:** write the test. Run it. Show that it fails, and that it fails for the right reason.
- **Green:** write the smallest code that passes. Run the tests. Show they pass.
- **Refactor:** clean up names and structure. Run the tests again. They must still pass.
- Keep every step small enough that red to green takes one sitting.

## Phases

Stop at the end of every phase. Give a phase review in the writing format: what we built, what it proves, and what's next.
Don't start the next phase until Ash says go.

| Phase | Goal | Done when |
| --- | --- | --- |
| 0 | Set up the repo, check licenses, raise the three early decisions | Smoke test passes. Trainer copy hash recorded. `docs/LICENSES.md` filled in. Decisions logged. |
| 1 | Offline golden reference: convert one file with the trainer's own `forward()` | Same input and noise give identical output. Our rewritten random functions match upstream exactly. |
| 2 | Streaming in Python: each part keeps state between chunks | Streaming matches offline at many chunk sizes, in float64 and then float32. |
| 3 | Load the trainer's model files (the `dump()` format) | Round trip `load(dump(model))` matches exactly. A real trainer output folder converts correctly. |
| 4 | Build the shipped engine: neural parts exported to ONNX, the rest in NumPy | The engine matches the Python fixtures, per part and end to end. Importing and running `dareda` never loads PyTorch. |
| 5 | Host interface: the `dareda.Engine` Python class | Fixtures pass through the class. Edge cases are handled. |
| 6 | Speed | RTF below 0.5 on one CPU thread. No new arrays made inside `process()` (buffers are reused). 30-minute soak test passes. |
| 7 | Offline release folder `dareda-<version>/` with a wheelhouse, plus `dareda_demo.py` | Installs and runs on a clean machine that has Python but no internet and no PyTorch. Ash hears converted audio. |

The full plan lives in `docs/PLAN.md`. Read it at the start of each phase.

## Technical facts

These were read from the trainer source. Verify each one with a test before you depend on it.

### Source

- Trainer: `fierce-cats/beatrice-trainer` on Hugging Face, MIT license.
- Pinned to commit `f34836de014b86956096878aecb8d3b17feaaa0b` (version 2.0.0-rc.0, `PARAPHERNALIA_VERSION = "2.0.0-rc.0"`).
- All model code is in one file: `beatrice_trainer/__main__.py`.
- **How to get it:** the Hugging Face repo stores its large files with Git LFS (*Git Large File Storage*: git keeps big files separately and downloads them on demand). The whole repo is about 456 MB.
    1. Run `git lfs install` once.
    2. Skip the large files for now: `export GIT_LFS_SKIP_SMUDGE=1`
    3. Clone it **outside** our repo, next to it: `git clone --no-checkout -c core.autocrlf=false https://huggingface.co/fierce-cats/beatrice-trainer ../beatrice-trainer`
    4. Check out the pinned commit: `git -C ../beatrice-trainer checkout f34836de014b86956096878aecb8d3b17feaaa0b`
    5. Copy only `beatrice_trainer/__main__.py`, `LICENSE`, `README.md`, `pyproject.toml`, and `assets/README.md` into `reference/upstream/`, keeping their folders.
    6. When a step needs the pretrained files, fetch only those: `git -C ../beatrice-trainer lfs pull --include "assets/pretrained/*"`
    7. Copy the pretrained files we need into `models/`, which is gitignored. Never copy the 456 MB into our repo.
- Only the first ~100k of its ~171k characters have been reviewed. The export routine (which files go into the output "paraphernalia" folder) is in the unread part. Read it at the start of Phase 3.

### Audio and frames

- Input is 16 kHz. Output is 24 kHz.
- One frame is 10 ms: 160 input samples, or 240 output samples (`hop_length = 240`).

### Model parts

- `PhoneExtractor`: strided convolutions (total stride 160, symmetric padding of 40 samples), then a `ConvNeXtStack` of 20 blocks, 128 channels, kernel 17.
  Every block has causal self-attention.
- **Attention detail:** frames are split into 4 interleaved groups (frame index mod 4). Each group attends causally over its own past.
  Offline, history is unlimited. Streaming needs a window (a Phase 2 decision).
  The attention appears to have no positional encoding (order comes from the convolutions). Verify this.
- `PitchEstimator`: features with window 560, hop 160, and padding of 200 on each side. Then a `ConvNeXtStack` of 9 blocks with `delay=1`.
  448 pitch bins, 96 bins per octave, base frequency 55 Hz.
- `VectorQuantizer`: a per-speaker codebook with top-k averaging. It's attached as a forward hook on `phone_extractor.head`.
- `ConverterNetwork.forward()`: embeds phone, pitch, energy features, speaker, and formant shift. Then it calls the `Vocoder`.
- **Alignment in `forward()`:** energy is shifted 1 frame later. Quantized pitch and pitch features are shifted 2 frames later.
  Both use reflect padding at the start.
- `Vocoder`:
    - The prenet is a `ConvNeXtStack` of 4 blocks with `delay=2` (20 ms), plus cross-attention to a fixed per-speaker key/value embedding.
    - `ir_generator` produces 512 coefficients per frame. `overlap_add` places an impulse response (length 512) at each pitch mark.
    - `aperiodicity_generator` feeds `generate_noise`.
    - The post-filter uses an FFT of size 768 per 240-sample frame. The final output is offset by 120 samples.

### Causal convolution

- `CausalConv1d(kernel k, dilation d, delay)` gives left context of `(k-1)*d - delay` frames and lookahead of `delay` frames.
- Confirm this with a unit test before building streaming state on it.

### Randomness

- `overlap_add` sets the initial phase with `torch.rand(batch_size)`.
- `generate_noise` uses `torch.rand((length + 1) * hop_length)`: uniform noise from -0.5 to 0.5.
- Replace both with injected noise from a counter-based generator: the value for sample N depends only on N and the seed.
  Implement the generator identically in the reference and in the shipped engine. Write its spec in `docs/NOISE_SPEC.md`.
- The running phase is accumulated in float64. Keep the streaming phase accumulator in float64.
- Pitch marks are found where the wrapped phase drops. Streaming must keep the previous sample's phase to detect a drop at a chunk boundary.

### Weight format (`dump()`)

- Raw little-endian arrays, written layer by layer in the fixed order given by `dump_layer` and each module's `dump()`.
- `merge_weights()` and `remove_weight_norm()` run before dumping. Norms, gains, and scales are folded into the weights.
- Attention query and key weights are pre-scaled by `1/sqrt(sqrt(head_dim))` and rearranged per head.
- bfloat16 arrays are written as the upper 16 bits of float32. VQ codebooks are float16.

### Models for development

- Use `assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz` until Ash's trained model is ready.
- The phone extractor and pitch estimator weights live in `assets/pretrained/` too. The engine needs them at run time.

## Testing rules

### The main test

For the same input and the same noise, streaming output in small chunks must match offline output within a tiny tolerance.

### Tolerances

- **float64 on CPU:** max absolute error at or below about 1e-9. This proves the logic is exact.
- **float32:** max absolute error at or below about 1e-4 of the peak sample, and SNR at or above 60 dB.
  *SNR* (signal-to-noise ratio) measures how small the difference is compared with the signal itself.
- Agree on the exact numbers with Ash in Phase 2. Log them in `docs/DECISIONS.md`.
- **Never loosen a tolerance to make a test pass** without asking Ash and logging why.

### Chunk sizes

- Test at 1, 2, 3, and 7 frames, plus random sizes from a fixed seed.
- From Phase 5 on, also test sizes smaller than one frame.

### What to compare

- Start of stream: follow the Phase 2 decision (copy the reflect padding, or skip the first frames).
- End of stream: compare only frames that streaming has finished.

### Fixtures

- A *fixture* is a saved test file: input, noise seed, settings, and expected output.
- Generate fixtures with a script in `tools/`. They must regenerate the same way every time.
- Store them in `tests/fixtures/`. Keep them small.

### Test names

Name each test for the behavior it checks. Example: `test_streaming_matches_offline_at_3_frame_chunks`.

## Early decisions (raise in Phase 0)

Ash has decided the engine language. Raise the other three as questions with options and a recommendation. Log all four in `docs/DECISIONS.md`.

| Decision | Options | Recommendation |
| --- | --- | --- |
| Engine language | **Decided: Python.** | Run time uses NumPy and ONNX Runtime only. PyTorch is dev-only: the reference, fixtures, and ONNX export. If a part won't export to ONNX cleanly, write that part in NumPy. |
| Offline packaging | Wheelhouse folder · bundled Python · installer | A release folder with `wheels/` (a *wheelhouse*: pre-downloaded install files for `dareda`, `numpy`, and `onnxruntime`) plus `models/`. Install with `pip install --no-index --find-links wheels dareda`. |
| Host interface | Python class · C library · local socket | Python class `dareda.Engine`: `Engine(model_folder, sample_rate=48000)`, `process(chunk)`, `set_speaker`, `set_pitch_shift`, `set_formant_shift`, `latency`, `reset()`. Input and output are float32 mono NumPy arrays. Same samples out as in, after a fixed delay. |
| Supported Python versions | One version · a small range | Match the host app's Python version, plus one newer. NumPy and ONNX Runtime install files are built per Python version, so the wheelhouse must include the host's version. Ask Ash which version the host app uses. |

## Licensing

- The trainer code is MIT. Keep its `LICENSE` file next to any copied code.
- Before anything is copied into `dist/` or shared, read the trainer's `README.md` (it holds the models' license) and `assets/README.md` (it lists their training data). Record each pretrained file's license in `docs/LICENSES.md`.
- Files needed at run time (phone extractor, pitch estimator, speaker models) may only go into `dist/` once `docs/LICENSES.md` marks them OK.
- ONNX files made from those weights carry the same license as the weights.
- Voice models of real people stay private. Never commit them, and never put them in a shared folder.

## Repo layout and tools

```
dareda/                   repo root (GitHub: Cvio/dareda)
reference/upstream/       untouched trainer copy + LICENSE + SOURCE.md (commit, sha256)
reference/beatrice_ref/   our Python reference: offline (injected noise) + streaming (uses PyTorch)
src/dareda/               the shipped package: NumPy + ONNX Runtime only, never PyTorch
tools/                    dev-only scripts: fixtures, ONNX export (dareda-convert), benchmarks, packaging
examples/                 dareda_demo.py sample host app (Phase 7)
tests/                    pytest tests
tests/fixtures/           small generated fixtures
models/                   local model files (gitignored)
docs/                     PLAN.md, PROGRESS.md, DECISIONS.md, LICENSES.md, NOISE_SPEC.md
dist/                     release folder (gitignored)
```

### Tools

- **Machine:** Windows laptop with an RTX 4070 (8 GB). The shell is Git Bash.
- **Python:** use `uv` with a `.venv` in the repo root. Run tests with `uv run pytest`.
- **Dependencies:** `pyproject.toml` lists run-time dependencies (`numpy`, `onnxruntime`) under `dependencies`. Dev-only tools (`torch`, `onnx`, `pytest`) go in a dev group. Use the CPU-only PyTorch build unless Ash asks for CUDA.
- **Network:** the dev machine may use the internet for setup. Shipped code may never use it.

## Git workflow

The repo is private on GitHub: `Cvio/dareda`. Work on `main`.

- **Commit after every step,** once its tests pass and the cleanup is done. One commit per step.
- **Commit message format:** `phase N: <what changed>`. Example: `phase 2: stream CausalConv1d with left-context state`.
- **Push only when Ash says so.** Ask at the end of each phase: "Ready to push?"
- Never force-push. Never rewrite history.
- Before each commit, show `git status` and confirm that no model files, audio, or `dist/` contents are staged.
- Set up `.gitignore` in Phase 0, before the first commit. It covers `models/`, `dist/`, `wheels/`, `.venv/`, `*.pt`, and `*.pt.gz`, plus `*.wav`, `*.bin`, and `*.onnx` everywhere except `tests/fixtures/`.

## Hard rules

- Never edit `reference/upstream/`. Changes go in `reference/beatrice_ref/`.
- No network calls, downloads, or telemetry in engine or host code.
- Never import PyTorch in `src/dareda/`. A test enforces it: after importing and running `dareda`, `"torch"` must not be in `sys.modules`.
- Don't add a dependency without asking Ash. Run-time dependencies are NumPy and ONNX Runtime only. Every dependency must install offline from the wheelhouse.
- Don't commit model weights, large audio, or `dist/`.
- Don't put files in `dist/` until `docs/LICENSES.md` marks them OK.
- One step at a time. Stop at every phase end.
- Never skip the questions step, unless Ash says "your call."
- Never claim a test passed without running it and showing the output.
