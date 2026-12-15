# Developing Dareda

## BLUF

This page is for anyone who changes the code. It shows which file does what, how to run the tests, and the rules.
Do the setup in the [README](../README.md) first.

## Outline

- **Dev and prod:** what ships, and what never does.
- **Code map:** which file does what.
- **Tests:** what they prove, and when to run which.
- **How we work:** test first, in small steps.
- **Rules:** things you never do.
- **Traps:** what already cost us time.
- **Where things are written down:** the other docs.

## Dev and prod

| | What it is | Who uses it |
| --- | --- | --- |
| **Dev** | This repo: tests, the PyTorch reference, the trainer copy, tools, and the live demo | Us |
| **Prod** | The `dareda` package in `src/dareda/` | Other apps. They install it with pip, and use `import dareda`. |

**Prod is a guest in other people's apps.** It never changes global settings, never prints, and never opens sound devices (D54).

Both hold a version of the same model:

| Version | Where | Job |
| --- | --- | --- |
| The reference | `reference/torch_ref/` | Slow, but proven to match the trainer. It uses PyTorch. It never ships. |
| The engine | `src/dareda/` | Small and fast. This is what ships. So far it holds only the noise generator. |

*The trainer* is the Beatrice 2 trainer. It makes the voice models, and its code defines what they compute. An untouched copy is in `reference/upstream/`.

## Code map

Sound goes through the reference in this order:

1. `live.py` or a tool hands over 16 kHz samples.
2. `streaming_layers.py` turns them into phone features and pitch.
3. `streaming_join.py` adds those together with the target voice.
4. `streaming_vocoder.py` turns the result into 24 kHz sound.
5. `streaming_converter.py` is the one class that runs steps 2 to 4.

| File in `reference/torch_ref/` | What it does |
| --- | --- |
| `streaming_converter.py` | `StreamingConverter`, the whole chain in small pieces. Start reading here. |
| `convert.py` | `convert()`, the whole chain on one complete clip. This is the trusted answer. |
| `streaming_layers.py` | The streaming layers, the phone extractor, and the pitch estimator |
| `streaming_join.py` | Joins phone features, pitch, and voice for the vocoder |
| `streaming_vocoder.py` | The streaming vocoder: pulses, noise, and the final filter |
| `vocoder.py` | Our copies of the trainer's two random functions, with the noise passed in |
| `pitch.py` | Our copy of the trainer's pitch features, and the table of pitches |
| `live.py` | The live demo's loop, without a sound card |
| `load_model.py` | Loads the model files |
| `model_files.py` | The names and hashes of the three model files, without PyTorch |
| `upstream.py` | Loads the trainer's code |
| `files.py` | Reads clips, and writes records |

| Other folders | What is in them |
| --- | --- |
| `src/dareda/` | The shipped package. `noise.py` gives the same noise for the same position, every time. `model_folder.py` reads the model files the trainer writes. |
| `tools/` | Scripts that you run. `fetch_models.py` downloads the model files. |
| `tests/` | The tests, in four folders: `rules/` (docs, licenses, hashes, Git, no PyTorch), `offline/` (whole clips), `streaming/` (small pieces), and `live/` (the live demo). `matching.py` holds the "streaming matches offline" check. |
| `tests/fixtures/` | Five test clips, and their saved conversions |
| `models/` | Your local model files and recordings. Git ignores it. |

## Tests

**The main idea:** converting in small pieces must give the same sound as converting the whole clip at once.

| When | Command | What runs |
| --- | --- | --- |
| While you work | `uv run pytest -m "not slow"` | The quick tests, on Python 3.12 |
| Everything, once | `uv run pytest` | Also the slow tests, but not the `exhaustive` ones |
| Before a commit | `uv run python tools/run_tests.py commit` | The quick tests on 3.11 and 3.13, everything but `exhaustive` on 3.12 |
| Before a push | `uv run python tools/run_tests.py push` | Every test on every version, `exhaustive` too |

- **`exhaustive` tests** try more chunk sizes of the slowest tests. Every run keeps the random sizes and 1-frame chunks, which catch the same mistakes (D58).
- **Why three Python versions?** The app that will use Dareda runs on 3.11, and we develop on 3.12. `tools/run_tests.py` tests 3.11, 3.12, and 3.13 side by side. uv downloads the missing ones by itself.
- **`skipped` tests** mean the model files are missing.
- **The table at the end of a run** shows how close each part came to its limit.

## How we work

- **Test first.** Write the test, see it fail, then write the code.
- **Small steps.** One commit for each step, with its tests passing.
- **Write plain Python.** Typed, documented, no clever tricks. People who don't know this project will read it.
- **Log choices** in [DECISIONS.md](DECISIONS.md). Code comments cite them by number, such as D47.

## Rules

- **Never edit `reference/upstream/`.** It is an untouched copy, and tests check its hashes.
- **Never import PyTorch in `src/dareda/`.** A test checks this.
- **Don't copy `convert()` into the engine.** It changes global settings on purpose, so that tests repeat exactly.
- **The reference may import `dareda`.** `dareda` never imports the reference.
- **Never loosen a tolerance** to make a test pass. The limits are in D26.
- **No new package** without asking first. At run time, the engine uses only NumPy and ONNX Runtime.
- **Never commit** model files, recordings, or a voice model of a real person.
- **Licenses:** add anything new to [LICENSE_REVIEW.md](LICENSE_REVIEW.md). Ask first before sharing.

## Traps

- **Changing the number type.** The trainer keeps two parts in a plain dictionary, `frozen_modules`. So `converter.double()` skips them without a warning. `tests/conftest.py` shows the fix.
- **A batch can hide a bug.** At a low pitch, one 10 ms piece can hold no pitch mark. A batch of five clips hid the crash, because one clip always had a mark.
- **Measure delay the way the host sees it.** Our first version was 841 samples late, although every part was right (D47).
- **One flipped pitch pick** moves every later pulse. The sound is as good, but the samples never match again (D33).

## Where things are written down

| Document | What it tells you |
| --- | --- |
| [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | The parts of the model, streaming, and the delay |
| [COMMANDS.md](COMMANDS.md) | Every script in `tools/`, with all its arguments |
| [PLAN.md](PLAN.md) | What we build next, and why. It ends with a word list. |
| [DECISIONS.md](DECISIONS.md) | Every choice in one line, and the open items |
| [NOISE_SPEC.md](NOISE_SPEC.md) | How the noise generator works, exactly |
| [LICENSE_REVIEW.md](LICENSE_REVIEW.md) | The licenses that a person still has to check |
| [CLAUDE.md](../CLAUDE.md) | Rules for the AI assistant, and facts about the trainer's code |
| [history/](history/) | How we got here: step notes, the full decision log, and the finished phases |
