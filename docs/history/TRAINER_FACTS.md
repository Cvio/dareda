# Trainer facts, as first read

> **History.** This was in `CLAUDE.md` until 2026-12-14. Paths and file names may have moved since.

## BLUF

These notes were made from the trainer's source before we wrote any code. The tested code in `reference/beatrice_ref/` has replaced most of them.

## Outline

- **Technical facts:** the source, the model parts, the randomness, and the weight format.
- **Early decisions:** the choices that were raised in Phase 0.

## Technical facts

These were read from the trainer source. Verify each one with a test before you depend on it.

### Source

- Trainer: `fierce-cats/beatrice-trainer` on Hugging Face.
- Pinned to commit `f34836de014b86956096878aecb8d3b17feaaa0b` (version 2.0.0-rc.0, `PARAPHERNALIA_VERSION = "2.0.0-rc.0"`).
- All model code is in one file: `beatrice_trainer/__main__.py`.
- **How to get it:** the Hugging Face repo stores its large files with Git LFS (*Git Large File Storage*: git keeps big files separately and downloads them on demand). The whole repo is about 456 MB.
    1. Run `git lfs install` once.
    2. Skip the large files for now: `export GIT_LFS_SKIP_SMUDGE=1`
    3. Clone it **outside** our repo, next to it: `git clone --no-checkout -c core.autocrlf=false https://huggingface.co/fierce-cats/beatrice-trainer ../beatrice-trainer`
    4. Check out the pinned commit: `git -C ../beatrice-trainer checkout f34836de014b86956096878aecb8d3b17feaaa0b`
    5. Copy only `beatrice_trainer/__main__.py`, `LICENSE`, `README.md`, `pyproject.toml`, and `assets/README.md` into `reference/upstream/`, keeping their folders.
    6. When a step needs the pretrained files, fetch only those: `git -C ../beatrice-trainer lfs pull --include "assets/pretrained/*"`
    7. Copy the pretrained files we need into `models/pretrained/`, which is gitignored. Never copy the 456 MB into our repo.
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
  The hook is off until `enable_hook()` is called. `load_converter()` calls it. Tested.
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
  There is one copy, `src/dareda/noise.py`, and the reference imports it. Its spec is `docs/NOISE_SPEC.md`.
- `CrossAttention` (in the vocoder prenet) applies 10% dropout even in eval mode. `load_converter()` sets it to 0 (decision D10). Tested.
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

## Early decisions (raise in Phase 0)

Ash has decided the engine language. Raise the other three as questions with options and a recommendation. Log all four in `docs/DECISIONS.md`.

| Decision | Options | Recommendation |
| --- | --- | --- |
| Engine language | **Decided: Python.** | Run time uses NumPy and ONNX Runtime only. PyTorch is dev-only: the reference, fixtures, and ONNX export. If a part won't export to ONNX cleanly, write that part in NumPy. |
| Offline packaging | Wheelhouse folder · bundled Python · installer | A release folder with `wheels/` (a *wheelhouse*: pre-downloaded install files for `dareda`, `numpy`, and `onnxruntime`) plus `models/`. Install with `pip install --no-index --find-links wheels dareda`. |
| Host interface | Python class · C library · local socket | Python class `dareda.Engine`: `Engine(model_folder, sample_rate=48000)`, `process(chunk)`, `set_speaker`, `set_pitch_shift`, `set_formant_shift`, `latency`, `reset()`. Input and output are float32 mono NumPy arrays. Same samples out as in, after a fixed delay. |
| Supported Python versions | One version · a small range | Match the host app's Python version, plus one newer. NumPy and ONNX Runtime install files are built per Python version, so the wheelhouse must include the host's version. Ask Ash which version the host app uses. |
