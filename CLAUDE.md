# CLAUDE.md: Dareda

## BLUF

This repo builds **Dareda** (だーれだ, Japanese for "guess who?"), its own small, offline, real-time voice converter for conversation. It runs voice models made by the Beatrice 2 trainer.
Work test-first, one small step at a time, and teach the developer you're working with as you go.

Each developer's working style and writing format live in their own `~/.claude/CLAUDE.md`. The writing rules below apply to everyone.

## Outline

- **Read first:** where the facts are.
- **Writing format:** how every message and doc is written.
- **Dev and prod:** what ships, and what never does.
- **The step loop:** what to do before, during, and after every step.
- **TDD rules:** red, green, refactor.
- **Phase ends:** what to check before the review.
- **Hard rules:** things you never do.
- **Testing rules:** the main test and its limits.
- **Git workflow:** when to commit, when to push.
- **Names:** how to write "Dareda".
- **Trainer facts:** what the next phases need.

## Read first

| Document | When |
| --- | --- |
| `docs/DEVELOPING.md` | Every session: the code map, test commands, and traps |
| `docs/HOW_IT_WORKS.md` | To explain the model to a newcomer |
| `docs/COMMANDS.md` | Before running or changing a script. Remake it with `tools/make_commands_doc.py`. |
| `docs/PLAN.md` | At the start of each phase |
| `docs/DECISIONS.md` | Before changing a choice. It also lists the open items. |
| `docs/LICENSE_REVIEW.md` | Before adding a package, a model file, or audio |
| `docs/history/` | Only for reasons and measurements |

The machine is a Windows laptop. The shell is Git Bash. Use `uv` for everything: `uv run pytest`.

## Writing format

Every message, plan, explanation, and doc uses this structure:

1. **BLUF** ("bottom line up front"): one or two sentences. What this is and why it matters.
2. **Outline:** short bullets, one idea each.
3. **Details:** each bullet expanded, in the same order, under matching headings.

- Plain words. Short sentences, under 25 words.
- Define every technical term the first time it appears, in one simple sentence.
- Paragraphs are three sentences at most. No walls of text.
- Use tables for options and comparisons.
- No filler openers, and no hedging filler.

## Dev and prod

| | What it is | Who uses it |
| --- | --- | --- |
| **Dev** | This repo: the tests, the PyTorch reference, the trainer copy, the tools, and the live demo | Us |
| **Prod** | The `dareda` package in `src/dareda/` | Other apps. They install it with pip, and use `import dareda`. |

`dareda` runs inside other people's apps. So the prod rules below are strict.
The reference's `convert()` changes global settings on purpose, so that tests repeat exactly. The engine must not copy that.

## The step loop

Every step follows this loop. Never skip a part.

1. **Explain.** Say what we're doing and why, in the writing format.
2. **Test plan.** Say which test we'll write and what passing it proves.
3. **Questions.** Ask 1 to 3 questions about the choices involved.
   Give the options and your recommendation for each. Then **stop and wait** for the developer's answer.
   If they say "your call" on a question, take your recommendation and log it.
4. **Build with TDD.** See the next section.
5. **Summarize.** Say what changed (files and behavior) and what the developer should now understand.
6. **Check understanding.** Ask 1 or 2 short questions. For example, ask them to explain an idea back, or to predict what a test would do.
   Wait for their answer. If it's off, give one hint and ask again.
7. **Record.** Add step notes to `docs/history/PROGRESS.md`.
   Log each decision as one line in `docs/DECISIONS.md`, with its details in `docs/history/DECISIONS_FULL.md`.

One step at a time. Don't start the next step until the developer says go.

## TDD rules

- If a `tdd` skill is available, load it at the start of each step and follow it.
  If it conflicts with this file on pacing or questions, this file wins.
- **Red:** write the test. Run it. Show that it fails, and that it fails for the right reason.
- **Green:** write the smallest code that passes. Run the tests. Show they pass.
- **Refactor:** clean up names and structure. Run the tests again. They must still pass.
- Keep every step small enough that red to green takes one sitting.

## Phase ends

Do these in order, then stop. Don't start the next phase until the developer says go.

1. **Fresh-clone test.** Clone the repo into an empty folder. Follow only the README until you have a converted file. Fix anything it finds.
2. **README status.** Update the status table and its date.
3. **New-user docs.** Write the ones that `docs/PLAN.md` plans for this phase.
4. **Phase review,** in the writing format: what we built, what it proves, and what's next.
5. **Ask:** "Ready to push?"

## Hard rules

**Code**

- Never edit `reference/upstream/`. Changes go in `reference/torch_ref/`.
- Never import PyTorch in `src/dareda/`. Never put window code there either.
- The reference may import `dareda`. `dareda` must never import the reference.
- No network calls, downloads, or telemetry in engine or host code. Dev tools may download during setup.
- Don't add a dependency without asking the developer you're working with.
- Run-time dependencies are NumPy and ONNX Runtime only, and must install offline. Don't force one ONNX Runtime variant: the host may already use the CPU, GPU, or DirectML one.
- The engine's delay is fixed and exactly reported. It never changes with chunk size or load.
- Nothing in the engine's design may force new arrays on every `process()` call.
- Write plain, typed, documented Python. Other developers will read it. No clever tricks.
- Dareda is its own engine. Name our code by what it does, not after Beatrice 2. Mention Beatrice 2 only as the trainer, the upstream source, and credit. Never rename the trainer's own names, `reference/upstream/`, or license files.

**Prod: the `dareda` package**

- It never changes global settings: no thread counts, no PyTorch or ONNX Runtime global flags, no logging setup.
- It never prints.
- It never opens sound devices.

**Sharing and privacy**

- Ask the developer you're working with before adding any file to `dist/` or sharing anything outside the team. Never make a license judgment; add new items to `docs/LICENSE_REVIEW.md` for a person to check.
- Never change a license text. Keep the trainer's license file next to any copied code.
- Voice models of real people stay private. Never commit them, and never put them in a shared folder. The same goes for recordings.
- Don't commit model weights, large audio, or `dist/`.

**Working**

- One step at a time. Stop at every phase end.
- Never skip the questions step, unless the developer says "your call."
- Never claim a test passed without running it and showing the output.
- Never change or reuse a D number. Code comments cite them.
- Never write any developer's name or personal details in the repo's docs, code, or tests. Refer to "the developer you're working with".

## Testing rules

- **The main test:** for the same input and noise, streaming in small chunks must match offline conversion.
- **Limits (D26):** float64 within 1e-9. Float32 within 1e-4 of the peak, and at least 60 dB SNR.
  *SNR* (signal-to-noise ratio) measures how small the difference is compared with the signal.
- **Never loosen a limit** to make a test pass without asking the developer you're working with, and logging why.
- **Chunk sizes:** 1, 2, 3, and 7 frames, plus random sizes from a fixed seed. From Phase 5 on, also sizes smaller than one frame.
- **End of a stream:** compare only frames that streaming has finished.
- **Fixtures** (saved test files) come from a script in `tools/`. They must regenerate the same way. Keep them small.
- **Test names** say what behavior they check, such as `test_streaming_matches_offline`.
- **Break it on purpose:** after a step, change the code in small wrong ways. A test must notice each one.
- **Never pipe pytest into another command when its result matters.** Save its output to a file and check pytest's own exit code before committing.
  `tools/run_tests.py` does both, so use it before a commit.

## Git workflow

The repo is private on GitHub: `Cvio/dareda`. Work on `main`.

- **Commit after every step,** once its tests pass. One commit per step.
- **Message format:** `phase N: <what changed>`, or `docs: <what changed>`.
- **Before each commit,** show `git status`. Check that no model files, audio, or `dist/` contents are staged.
- **Push only when the developer says so.** Before a push, run the push-level tests.
- Never force-push. Never rewrite history unless the developer explicitly asks.

## Names

| Where | Form |
| --- | --- |
| Prose, docs | Dareda |
| README title only | だーれだ |
| Package and repo | `dareda` |
| Main class | `dareda.Engine` |
| One-call offline conversion (Phase 5) | `dareda.convert_file` |
| Model converter (Phase 4, dev only) | `dareda-convert` |
| Sample host app (Phase 7) | `examples/dareda_demo.py` |
| Release folder | `dareda-<version>/` |

- Code, file names, and paths stay ASCII.
- Call the Beatrice 2 trainer "the trainer".

## Trainer facts

All model code is in `reference/upstream/beatrice_trainer/__main__.py`. Our copy is pinned to commit `f34836de014b86956096878aecb8d3b17feaaa0b`, version 2.0.0-rc.0.

The streaming code in `reference/torch_ref/` is the tested description of how the model works. These facts are not tested yet. Check each one with a test before you depend on it.

- **Unread part:** only the first ~100k of ~171k characters were reviewed. The export code is in the rest. Read it at the start of Phase 3.
- **Weight format (`dump()`):** raw little-endian arrays, layer by layer, in the order given by `dump_layer` and each module's `dump()`.
- **Before dumping,** `merge_weights()` and `remove_weight_norm()` run. They fold norms, gains, and scales into the weights.
- **Attention** query and key weights are pre-scaled by `1/sqrt(sqrt(head_dim))` and rearranged per head.
- **Number types:** bfloat16 arrays are the upper 16 bits of float32. VQ codebooks are float16.
- **Until there is a trained voice,** use the base checkpoint in `models/pretrained/`. The phone extractor and pitch estimator files there are also needed at run time.
