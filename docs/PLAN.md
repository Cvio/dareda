# Dareda: Project Plan

Dec 12, 2026

## BLUF

We will build Dareda (だーれだ, Japanese for "guess who?"), a small engine that changes a voice in real time, using the open Beatrice 2 trainer code as the source of truth. The engine is plain Python: NumPy and ONNX Runtime at run time, with no PyTorch in the shipped package. Nine phases take us from "convert one file" to "engine running inside an app," and every phase is proven by a test against a trusted version.

## Outline

- **How the plan works:** one trusted version, and everything else must match it.
- **Assumptions:** what I assumed so you didn't have to answer questions first.
- **Phase 0:** set up the project, check licenses, make the three big decisions.
- **Phase 1:** convert one file offline. This becomes the trusted version.
- **Phase 2:** convert in small chunks, still in Python.
- **Phase 3:** read the model files the trainer writes.
- **Phase 4:** build the real engine in Python, with ONNX Runtime and NumPy.
- **Phase 5:** build the `dareda.Engine` class that host apps use.
- **Phase 5b:** build a desktop app around the engine, with a menu of voices.
- **Phase 6:** make it fast enough for real time.
- **Phase 7:** pack it for offline use and prove it on a clean machine.
- **Risks:** what could go wrong, and the backup plan.
- **Glossary:** every technical term in one place.

## How the plan works

Every new version must match the version before it, starting from the trainer's own offline conversion. That chain of matching tests is how we know the final engine is right.

- **One trusted version.** Phase 1 makes a *golden reference*: a trusted output that everything else is compared against. It is the trainer's own offline conversion, made repeatable.
- **A chain of matches.** Streaming Python must match offline Python. The engine must match streaming Python. The host doorway must match the engine.
- **Randomness under control.** The *vocoder* (the part that turns sound features back into a waveform) adds random noise and starts at a random phase. We replace those random calls with *noise by position*: sample number N always gets the same noise, whether we process the audio all at once or in chunks.
- **Small steps, test first.** Each step starts with a failing test, then the code that passes it, then a cleanup. This is called *test-driven development* (TDD).
- **You decide the big things.** Each phase lists its choices with my recommendation. Claude Code will ask you before writing code.

## Assumptions

I made six assumptions instead of asking you first. Change any of them and I'll update the plan.

- **No waiting on training.** The trainer ships a pretrained base model (`assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz`). We develop with it until your own trained model is ready.
- **"Offline" means the shipped folder.** Your development machine may use the internet once, to download the trainer and tools. The folder you copy by USB never needs it.
- **Pinned trainer version.** We use one exact version of the trainer: commit `f34836d`, version 2.0.0-rc.0. *Pinned* means we never silently move to a newer one.
- **The trainer file is half-read.** I read the model part of `__main__.py` (about 100k of 171k characters). The export part, which names the model files, is in the rest. Phase 3 starts by reading it.
- **Dareda is for conversation.** The host streams video, and people talk. Singing is not a goal (D37).
- **Host apps use 48 kHz.** Most voice and video apps work at 48,000 samples per second. The engine needs 16 kHz in and gives 24 kHz out, so something must convert. Phase 5 decides who.
- **The host app is Python.** Dareda ships as a Python package. A C library could be added later for non-Python apps.

## Phase 0: Set up, check licenses, decide the big three

We set up the project and make the decisions that shape everything else. The engine language is already decided: Python, using NumPy and ONNX Runtime, so every developer on the team can read and change it.

### What we build, and why

- **The repo and folders.** A clear layout, so every later file has a home.
- **An untouched copy of the trainer.** Kept read-only, so we can always compare against the original. We record its commit and a fingerprint (a *hash*: a short code that changes if even one byte of the file changes).
- **LICENSES.md.** One line per file: what it is, its license, and whether we may ship it. The engine needs some pretrained files at run time, so their license decides what goes in the shipped folder.
- **DECISIONS.md.** A log of each choice and why. Future you, and future Claude sessions, read it instead of re-deciding.

### How we test it, and why that proves it works

- **A smoke test.** A *smoke test* is a tiny test that just proves the setup runs. It imports the trainer code and builds the model.
- **A hash check.** It confirms our copy is the exact file we read.
- **Why this proves it:** if the import works and the hash matches, we are building on the exact code we studied.

### What you should understand by the end

- Which files the engine needs at run time: the phone extractor, the pitch estimator, and your speaker model.
- Which files are for training only: noise clips, room-echo clips, and the base checkpoint.
- What each license allows.
- Why PyTorch is on your dev machine but never in the shipped package.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Engine language | **Decided: Python** | NumPy and ONNX Runtime at run time | The host app is Python, and the team knows Python. PyTorch stays on the dev machine as the judge and the ONNX exporter. |
| Packaging | A release folder with a wheelhouse · bundled Python · installer | A release folder with a wheelhouse | The other machine installs with no internet: `pip install --no-index --find-links wheels dareda`. |
| Host doorway | Python class · C library · local socket | Python class: `dareda.Engine` | The host app is Python, so a class is the simplest doorway. A C library or socket can be added later if a non-Python app needs one. |
| Python versions | One version · a small range | The host app's version, plus one newer | NumPy and ONNX Runtime install files are built per Python version, so the wheelhouse must match the host app's Python. |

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
- **Many chunk sizes.** 1, 3, and 7 frames, plus random sizes. Proves the state is carried correctly no matter how the audio is cut.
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

## Phase 3: Read the model files

We teach our code to load the exact model files the trainer writes. Then any model you train on the 5090 drops straight into the engine.

### What we build, and why

- **Read the export code first.** The second half of `__main__.py` lists which files go in the trainer's output folder.
- **A loader.** It reads those files back into our streaming Python model.
- **Read what each voice is called.** The trainer's `beatrice_paraphernalia_<name>.toml` file lists the model's name and description. For each voice it has a name, a description, an average pitch, and the file name of a picture. We read them if they exist, so the app in Phase 5b has something to show (D51).
- **How the files work.** Each part's `dump()` method writes raw numbers, one layer after another, in a fixed order. Before that, the trainer *merges* the model: it folds normalization steps and scale factors into the weights, so the engine has less math to do.
- **Why:** the engine must load trainer output directly, with no PyTorch and no Python-only file formats at run time.

### How we test it, and why that proves it works

- **Merge test.** The merged model gives the same output as the unmerged one, within tolerance. Proves we understand the folding.
- **Round-trip test.** Save a model with `dump()`, load it back, and every number matches exactly. Proves the loader reads every number in the right order.
- **Voice-info test.** The names, descriptions, and pictures come back as written. A missing or empty one is fine, and a picture path may not leave the model folder. Proves the menu can't crash on a half-filled file.
- **Real-folder test.** Load a real trainer output folder, convert audio, and match the same model loaded the PyTorch way.

### What you should understand by the end

- The byte layout: which layer comes first, each array's shape, and number types. Most weights are float32. Some are float16 or bfloat16 (smaller number formats that use 2 bytes instead of 4).
- Every file in the output folder and its job.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| File format | The trainer's format as-is · convert to our own | The trainer's format as-is | Every trained model works with no extra step. The official Beatrice tools can still load the same files. |
| Safety checks | None · a small manifest file with fingerprints | Add a manifest | A *manifest* lists each file and its hash. The engine can then give a clear error if a file is missing or damaged, instead of producing strange audio. |

## Phase 4: Build the real engine

We build the Python engine that ships. The neural network parts run in ONNX Runtime, and the sound-processing parts run in NumPy. PyTorch is used only on your machine, to make the ONNX files and to judge the results.

### What we build, and why

- **ONNX versions of the streaming neural parts.** We *export* each part: save the PyTorch version as an ONNX file another engine can run. Each one takes an audio chunk plus its state as inputs, and returns its output plus the new state.
- **A converter tool, `dareda-convert`.** A trainer output folder goes in. ONNX files and a manifest come out. It runs on the dev machine only.
- **NumPy parts.** Pitch sampling, feature alignment, placing pulses at pitch marks, noise, and the final FFT filter (`numpy.fft`). An *FFT* (fast Fourier transform) switches sound between a waveform and its list of frequencies.
- **Why:** the shipped package needs only NumPy and ONNX Runtime, about 50 MB in all, instead of several GB for PyTorch.

### How we test it, and why that proves it works

- **Fixtures.** A *fixture* is a saved test file. A Python script writes them: input audio, noise seed, and expected output, both per part and for the whole chain.
- **Each ONNX part matches its PyTorch twin.** Within float32 tolerance, at several chunk sizes.
- **The whole engine matches the fixtures.** End to end, within float32 tolerance.
- **No-PyTorch test.** After importing `dareda` and converting audio, the test checks that PyTorch was never loaded. This guards the promise that the other app never carries PyTorch.
- **Why this proves it:** the fixtures come from the streaming Python reference, which already matches the trainer. So matching the fixtures means matching the trainer.

### What you should understand by the end

- How state goes into and comes out of each ONNX call.
- Which parts run in ONNX Runtime and which in NumPy, and why.
- Why the real-time path should reuse arrays instead of making new ones each call. Making new arrays can trigger Python's memory cleanup at random moments, and a pause causes a click in the audio.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Split between ONNX and NumPy | Everything in ONNX · neural parts in ONNX, sound processing in NumPy · everything in NumPy | Neural parts in ONNX, sound processing in NumPy | The neural parts are where the heavy math is. The sound-processing steps are simple loops that don't export well. |
| Attention in ONNX | Export as-is · rewrite with an explicit cache | Rewrite with an explicit cache | Standard attention export can't stream. An explicit *cache* (stored past keys and values) makes the state visible and testable. |
| Speed tricks | Now · later | Later (Phase 6) | Correct first, then fast. Speed tricks make code harder to check. |
| Flipped codebook picks (open, D33) | Allow a flip where the gap is smaller than the rounding error · never allow one | Decide after measuring ONNX Runtime | The codebook picks the 4 nearest entries, and ONNX Runtime rounds differently. |
| Run-time dependencies | Case by case | NumPy and ONNX Runtime only | Every dependency must install offline from the wheelhouse. |

## Phase 5: Build the doorway for host apps

We give the engine one small, stable Python class that any Python app can use. The host app adds voice conversion with a few lines of code.

### What we build, and why

- **The `dareda.Engine` class.**
  - `dareda.Engine(model_folder, sample_rate=48000)` starts an engine.
  - `engine.process(chunk)` converts a float32 NumPy array. The same number of samples come out as went in, after a fixed delay.
  - `set_speaker`, `set_pitch_shift`, and `set_formant_shift` change the voice. *Formant* is the "shape" of a voice that makes it sound bigger or smaller, separate from pitch.
  - `engine.latency` reports the total delay the host sees, in samples at the host's sample rate. It counts the model's 661 output samples, the wait to fill a frame, and the sample-rate converter (D47).
  - The docstring says how much silence pushes out the last sound when a stream ends (D48).
  - `engine.reset()` clears memory between sessions.
- **Type hints and docstrings.** Other developers can learn the class from their editor without reading the inside.
- **A built-in sample-rate converter.** Our own small one in NumPy, so we don't add SciPy (about 40 MB).
- **Why:** one small doorway is easy to learn, easy to test, and hard to break.

Example host code:

```python
import dareda
engine = dareda.Engine("models/voice")
out = engine.process(chunk)   # float32 array in, same size out
```

### How we test it, and why that proves it works

- **Fixtures through the class.** Results through `dareda.Engine` match the Phase 4 fixtures. Proves nothing breaks at the boundary.
- **Odd chunk sizes.** Including sizes smaller than one frame. Proves the engine's internal buffering works.
- **Exact delay, end to end.** `engine.latency` is right to the sample, at every chunk size and at each host sample rate. The host syncs video to it.
- **Silence and resets.** Proves no leftover sound leaks between sessions.
- **Two engines at once.** Proves they don't share memory by accident.
- **Bad input.** A missing model folder raises a clear error message, not a crash.

### What you should understand by the end

- What a public *API* is: the small set of names other code may use. Everything else can change freely.
- Why "same samples out as in, plus a fixed delay" is how audio plug-ins behave. Host apps already know how to handle it.
- The threading rule: `process()` runs on the host's audio thread, so it must never wait on locks or build large new arrays.
- The *GIL* (global interpreter lock): Python runs one thread of Python code at a time. NumPy and ONNX Runtime release it during heavy math, so the host's other threads keep running.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Who converts the sample rate | The engine accepts 44.1 or 48 kHz and converts inside · the host must send 16 kHz | The engine converts inside | Host apps run at 48 kHz. Built-in conversion makes the engine one drop-in piece. It adds about 1 to 2 ms of delay. |
| Sample format | float32 mono NumPy array · 16-bit integers · stereo | float32 mono | Matches what the model uses. The host can mix to mono first. |
| Output size | Same count as input · whatever is ready | Same count as input | Simpler for host apps. It matches audio plug-in rules. |
| Report input that is too loud (open, D35) | A counter · a flag | Decide in Phase 5 | Bad audio from the host should be visible, not silent. |
| Skip silence in the attention memory (low priority, D39) | A setting · leave it as the trainer has it | Leave it | After a long pause, speech sounds match a little less well, but Ash could not hear it. |

## Phase 5b: Build the desktop app

Dareda should run with or without a window, like Beatrice 2. We build an app on top of `dareda.Engine`. The engine knows nothing about the app (D51).

It is called 5b so that every older note about Phases 6 and 7 stays right.

### What we build, and why

- **A menu of voices.** Each entry shows the name, description, and picture from Phase 3. If one is missing, the menu shows a plain stand-in.
- **Sliders.** Pitch shift and formant shift first. Others can follow, so the list of settings comes from one table in the code.
- **Device pickers.** One for the microphone, and one for the headphones or a virtual cable.
- **Level meters.** One for the sound going in, and one for the sound coming out.
- **Status.** The total delay, plus late and dropped chunks, as in the live demo.
- **Its own folder, `app/`, with its own list of packages.** The `dareda` package stays *headless*: no window code and no window packages, because the host app imports it as a library.
- **Why:** people on the team can use and judge voices without writing Python.

### How we test it, and why that proves it works

- **Headless test.** Importing and running `dareda` loads no window toolkit and no sound card package. Proves the host app gets only the engine.
- **Logic without a window.** Choosing a voice or moving a slider is tested with a fake engine. Proves the controls do the right thing.
- **Sound without a sound card.** The audio loop runs against a fake sound card, as in `tests/test_live_loop.py`.
- **Offline start.** The app starts from the copied folder with the network off.
- **By hand.** You use it for ten minutes: switch voices while talking, and unplug the headset.

### What you should understand by the end

- Why the engine and the window must not know each other's insides.
- Why sound runs on its own thread. A slow window must never cause a gap in the sound.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Window toolkit (open) | Tkinter · PySide6 · local web page. See the table below. | Tkinter | It comes with Python's normal Windows installer. So it adds nothing to the offline folder. |
| Voices without a picture | A plain stand-in · leave it empty | A plain stand-in | The trainer writes the same "no image" picture for every voice. |
| Saving the settings | One file next to the app · Windows user folder | One file next to the app | The folder stays easy to copy, and nothing is written elsewhere. |

The three toolkits. All of them can work fully offline.

| Toolkit | Good | Bad |
| --- | --- | --- |
| **Tkinter (recommended)** | No extra package. Plain Python. Has menus, sliders, and simple drawing for meters. | Looks plain. Reads PNG and GIF pictures, but not JPEG, without one more package. |
| PySide6 | Looks modern. Strong widgets, good for many sliders. | A very large install. Its LGPL license has rules to follow when sharing. |
| Local web page | Easy to style. Needs only a browser. | Two languages (Python and JavaScript). It opens a port on the computer, and the level meters need a live connection. |

Before choosing, check that the target computers' Python includes Tkinter. The small "embeddable" Python for Windows does not.

## Phase 6: Make it fast enough

We measure how fast the engine runs and tune it until every chunk finishes well before the next one arrives.

### What we build, and why

- **A benchmark tool.** It measures speed and delay on your laptop.
- **Targeted speed fixes.** Only where measurements show time is lost.
- **Why:** real time means every chunk finishes in time, every time. One late chunk is an audible glitch.

Terms:

- *RTF* (real-time factor) is processing time divided by audio length. An RTF of 0.25 means 10 ms of audio takes 2.5 ms to process. Lower is better. Above 1.0 cannot keep up.
- *Latency* is the delay between sound going in and converted sound coming out.

### How we test it, and why that proves it works

- **Speed target.** RTF below 0.5 on one CPU thread of your laptop, aiming for 0.25.
- **Delay measurement.** We measure the engine's total built-in delay and record it. Expect roughly 30 to 50 ms before the sound card adds its own.
- **No new arrays per call.** A test uses Python's `tracemalloc` (its built-in memory tracker) and checks that memory doesn't grow across thousands of `process()` calls.
- **30-minute soak test.** A *soak test* runs the engine for a long time. It proves there is no slow drift, no growing memory, and no glitch that shows up only after minutes.
- **Fixtures still pass.** Proves the speed fixes didn't change the sound.

### What you should understand by the end

- Where the time goes, part by part.
- Why fewer, bigger ONNX calls are faster. Each call has a fixed cost, separate from the math inside it.
- Why a GPU may not help here. For a tiny model and 10 ms chunks, handing work to the GPU can cost more than the work itself. ONNX Runtime's GPU version also needs CUDA libraries that are gigabytes in size.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| GPU path | Build one · skip it | Skip unless the CPU misses the target | Smaller install, and it runs on any laptop. |
| CPU threads | One · several | One | One thread gives steady timing and leaves the host app room to work. |
| Block size if too slow | Keep 10 ms · move to 20 ms | Keep 10 ms unless the target is missed | 20 ms blocks halve the per-call overhead but add 10 ms of delay. |

## Phase 7: Pack for offline use and prove it

We build the folder you copy by USB, plus a sample app that uses it. Then we prove it installs and works on a machine with no internet.

### What we build, and why

- **The release folder, `dareda-<version>/`.**
  - `wheels/`: install files for `dareda`, NumPy, and ONNX Runtime, for the chosen Python versions.
  - `models/`: ONNX files and the manifest for your speaker model.
  - `examples/dareda_demo.py`: the sample host app.
  - `app/`: the desktop app from Phase 5b.
  - Licenses and a short README with the install command.
- **The sample host app.** Microphone in, engine, speakers out. It can also send output to VB-CABLE, so other apps can use the converted voice. It also has a file mode: WAV in, WAV out. It uses `sounddevice`, a small audio library, for the microphone and speakers. That library is for the demo and the app (Phase 5b) only, not the engine.
- **Why:** this is your definition of done, made real.

### How we test it, and why that proves it works

- **Clean-machine test.** Use another Windows PC, or a fresh virtual machine, that has Python but no PyTorch, with the network turned off. Install with `pip install --no-index --find-links wheels dareda`. Run the demo. You hear converted audio.
- **File-mode test.** WAV in, WAV out, compared against the fixtures. Proves the release build matches the tested build.
- **No-network check.** The app runs with the network disabled, and nothing tries to connect.
- **No stray files.** Nothing is written outside the folder and the Python environment.
- **Why this proves it:** a clean machine has none of your development tools. If it works there, it works anywhere you copy it.

### What you should understand by the end

- Every file in the folder and why it is there.
- The exact steps another developer takes to add Dareda to their app.

### Your choices

| Choice | Options | Recommendation | Why |
| --- | --- | --- | --- |
| Sample app style | Console · small window | Console | Fewer moving parts. It proves the engine, not a user interface. |
| Demo audio library | `sounddevice` · `pyaudio` | `sounddevice` | Its install file includes the audio driver code, so it installs offline with no extra steps. |
| Version numbers | None · engine and model versions | Both, shown at startup | When something sounds wrong, you can tell which build made it. |

## Risks

Seven risks are worth watching. Each has a backup plan.

| Risk | What could happen | Backup plan |
| --- | --- | --- |
| Unread export code | The model files hold something we don't expect yet. | Phase 3 starts by reading the rest of `__main__.py`, before any loader code. |
| Attention window | Our window differs from the official engine, so our output sounds slightly different from Beatrice's. | Keep the window a setting. Compare by ear against the official VST. |
| Pretrained file licenses | The phone extractor or pitch estimator may limit sharing. | Personal use is a low concern. Check LICENSES.md before giving the folder to anyone. |
| ONNX export trouble | Causal attention or a sound-processing step won't export cleanly. | Rewrite that step with an explicit cache, or write it directly in NumPy. |
| Python speed | Python's per-call overhead makes 10 ms chunks too slow. | Fewer, bigger ONNX calls. If still slow, 20 ms blocks at the cost of 10 ms more delay. |
| Precision across engines | ONNX Runtime and PyTorch never match exactly. | Compare with agreed tolerances, never exact equality. Log the tolerances in DECISIONS.md. |
| A real person's voice | A voice model of a real person gets shared by accident. | Keep voice models out of the repo and out of any shared folder. |

## Glossary

Every technical term in this plan, in one place, sorted A to Z.

| Term | Meaning |
| --- | --- |
| API | The small set of names other code may use. Everything else can change freely. |
| Attention | A step that lets the model look back over earlier moments and pick what matters. |
| Cache | Stored past values, kept so they don't have to be computed again. |
| Causal | Uses only past and present sound, plus a few milliseconds of lookahead. |
| Convolution | A small sliding filter that mixes each moment with its neighbors. |
| Export | Saving a PyTorch model as an ONNX file another engine can run. |
| Fixture | A saved test file: input, settings, and the expected output. |
| FFT | Fast Fourier transform. Switches sound between a waveform and its list of frequencies. |
| Formant | The "shape" of a voice that makes it sound bigger or smaller, separate from pitch. |
| Frame | One 10 ms slice of sound: 160 input samples or 240 output samples. |
| GIL | Global interpreter lock: Python runs one thread of Python code at a time. |
| Golden reference | A trusted output that everything else is compared against. |
| Hash | A short code computed from a file. It changes if even one byte changes. |
| Latency | The delay between sound going in and converted sound coming out. |
| Lookahead | How far ahead the model peeks before it can produce output. |
| Manifest | A file that lists each model file and its hash. |
| Merge | Folding normalization steps and scales into the weights before saving. |
| NumPy | The standard Python library for fast math on arrays of numbers. |
| ONNX Runtime | A small, fast engine that runs neural networks saved in the ONNX format. |
| Pinned | Locked to one exact version. |
| RTF | Real-time factor: processing time divided by audio length. Below 1.0 keeps up. |
| Seed | The starting number for a random generator. The same seed gives the same numbers. |
| Smoke test | A tiny test that just proves the setup runs. |
| Soak test | A long run that catches slow drift, memory growth, and rare glitches. |
| State | The small memory a part keeps between chunks. |
| TDD | Test-driven development: failing test first, then code that passes it, then cleanup. |
| Tolerance | The allowed difference when comparing two outputs. |
| Vocoder | The part that turns sound features back into a waveform. |
| Wheel / wheelhouse | A wheel is a Python install file. A wheelhouse is a folder of them, for offline installs. |
