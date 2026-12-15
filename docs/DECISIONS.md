# Decisions

## BLUF

Every choice we made, in one line each, plus what is still open. Check here before you change one.
The reasons and measurements are in [history/DECISIONS_FULL.md](history/DECISIONS_FULL.md), under the same numbers.

## Outline

- **Open items:** what still needs a decision, and when.
- **All decisions:** one line each.
- **Adding one:** where to write it.

## Open items

| Item | Decide in | See |
| --- | --- | --- |
| Review every license | A person, before sharing anything | D9 |
| Rewrite the Git history or not | Before anyone is added to the repo | None |
| Which ONNX Runtime package and version the host app uses | Before Phase 4 ends | D12 |
| Is one flipped pick allowed, if rounding caused it? | Phase 4 | D33 |
| Tell the host when its input is far too loud: a counter or a flag? | Phase 5 | D35 |
| Skip silence in the attention memory (low priority) | Phase 5 | D39 |
| Chunk size of the shipped engine | Phases 5 and 6 | D50 |
| How `dareda` works with each ONNX Runtime variant, without forcing one | Phase 5 or 7 | D56 |
| Which file types `dareda.convert_file` reads | Phase 5 | D55 |
| How others get `dareda`: a wheel, the private repo, or a package index | Phase 7 | D57 |
| Window toolkit for the desktop app. Tkinter is recommended. | Phase 5b | D51 |
| Light pops in the live demo. The cause is not proven. | Needs a fresh live recording, made with `--record` | D52 |
| Slight robotic tone (low priority) | When there is a trained voice | D46 |
| High notes cut out on singing (after Phase 7) | When Phase 7 is done | D37 |
| On speech, 23% of voiced frames are over 50 cents off the input pitch | No date | D22 |

## All decisions

| Number | Decision |
| --- | --- |
| D1 | The engine is Python, with NumPy and ONNX Runtime. PyTorch is dev-only. |
| D2 | It supports Python 3.11, 3.12, and 3.13. We develop on 3.12. The host uses 3.11. |
| D3 | It ships as a folder with all install files inside, so it installs offline. |
| D4 | Host apps use one class, `dareda.Engine`, with float32 mono NumPy arrays. |
| D5 | We download only the three model files we need, with `tools/fetch_models.py`. |
| D6 | We keep five small trainer files in `reference/upstream/`. |
| D7 | The dev packages are the ones the trainer imports. PyTorch is the CPU build. |
| D8 | The trainer is loaded only through `load_trainer()`. |
| D9 | A person reviews all licenses. Claude never judges them. The repo only keeps a list. |
| D10 | We turn off the dropout that the trainer leaves on. Without this, no output repeats. |
| D11 | Tests use speaker 0. |
| D12 | The engine's delay is fixed and exactly reported. It must work with the host's ONNX Runtime. |
| D13 | The noise generator is SplitMix64, with a separate stream for each use. |
| D14 | There is one copy of the noise code, in `dareda`. The reference imports it. |
| D15 | Noise position 0 is the first random value that the trainer draws. |
| D16 | The vocoder copies got float64 in Phase 2, not in Phase 1. |
| D17 | `convert()` uses one thread and fixed math settings, so it repeats exactly. |
| D18 | There are five test clips: speech, a low voice, a sung scale, and two with silence. |
| D19 | Golden outputs are `.npy` files, with a JSON record of how each was made. |
| D20 | `convert()` needs at least 50 ms of audio. |
| D21 | Converted speech sounded good for speakers 0 and 100. |
| D22 | Open: pitch on speech. |
| D23 | Listening files live in `models/listening/`, numbered in review order. Old ones are in `archive/`. |
| D24 | Moved to the singing notes: clicks with the codebook off. |
| D25 | Moved to the singing notes: a codebook strength setting. |
| D26 | Streaming must match offline within 1e-9 in float64. In float32: 1e-4 of the peak, and 60 dB SNR. |
| D27 | State goes into `step()` and comes back out. Nothing is hidden. |
| D28 | A layer returns as many frames as it gets, and reports how late they are. |
| D29 | Real parts are tested on inputs recorded from `convert()`. |
| D30 | The phone extractor looks back 8 seconds. |
| D31 | Moved to the singing notes: a warm start. |
| D32 | The parts expect 120 silent samples first, so frames end where chunks end. For the whole chain, see D47. |
| D33 | Codebook picks are tested one by one. Open: the rule for a flip. |
| D34 | Our pitch code leaves out a check that crashes on very loud audio. |
| D35 | Open: report input that is far too loud. |
| D36 | Slow tests are marked `slow`. One script runs all three Python versions. |
| D37 | Dareda is for conversation, not singing. High notes move up the list after Phase 7. |
| D38 | The 8 seconds of history were confirmed on speech. 4 seconds is a safe fallback. |
| D39 | Long silence gets no special handling. The effect can be measured, not heard. |
| D40 | A stream starts as if 60 ms of silence came first. This adds no delay. |
| D41 | Speaker, pitch shift, and formant shift are fixed for each stream, until Phase 5. |
| D42 | Phase 2 ends with a live demo. It never ships. |
| D43 | Streaming takes each pitch from a fixed table, so rounding errors can't grow. |
| D44 | The vocoder holds back 1 output sample, to find a pitch mark at the end of a frame. |
| D45 | The float64 test covers the vocoder's final filter too. |
| D46 | Open: a slight robotic tone. It comes from the model. |
| D47 | The whole chain is exactly 661 output samples late: 27.54 ms. |
| D48 | The caller ends a stream by sending 30 ms of silence. |
| D49 | Weights are prepared once, before the stream starts. |
| D50 | The live demo uses 40 ms chunks. When late, it drops the oldest waiting input. |
| D51 | The desktop app is separate. The `dareda` package never has window code. |
| D52 | Open: light pops in the live demo. |
| D53 | History lives in `docs/history/`, and the other docs stay short. |
| D54 | The repo is dev. The `dareda` package is prod, and a good guest in other apps. |
| D55 | Phase 5 adds `dareda.convert_file` for recorded media, lined up with its input. |
| D56 | Open: ONNX Runtime variants. `dareda` must not force one. |
| D57 | Open: how others get `dareda`. Nothing public before the license review. |
| D58 | Most chunk sizes of five slow tests are `exhaustive`. Only the push run has them. |
| D59 | A loaded model must match, exactly, the trainer's model as its export rounds it: float16, plus its second rounding of query and key. Float16 against float32 is only measured. |
| D60 | The model-folder loader is in `src/dareda/`, with NumPy and `tomllib` only. |
| D61 | `fetch_models.py --training` gets the trainer's training assets. Opt-in, dev-only, checked by hash. |
| D62 | The tiny-train test runs on CPU, is `exhaustive`, and checks the output by numbers. Listening is a separate manual step. |
| D63 | Dareda is its own engine. Our code is named by what it does. Beatrice 2 is named only as the trainer, the upstream source, and credit. |
| D64 | Model file layouts share one ConvNeXt stack function. Each file's differences are clear parameters, not hidden special cases. |
| D65 | Output checks compare raw outputs, such as the pitch logits, and exactly where the math allows. |
| D66 | Never pipe pytest into another command when its result matters. Use `tools/run_tests.py` before a commit. |
| D67 | Merged weight-standardized layers run their weights as they are, in the golden and in the engine. The trainer's `forward()` would standardize them again. |

## Adding one

1. Take the next number. Never reuse or change a number, because code comments cite them.
2. Add one line here.
3. Add the reason and any measurements to [history/DECISIONS_FULL.md](history/DECISIONS_FULL.md).
