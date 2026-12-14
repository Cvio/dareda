# Dareda (だーれだ)

## BLUF

Dareda changes your voice into another voice while you talk. It runs on your own computer, with no internet.
This page takes you from an empty Windows PC to passing tests and a working live demo.

## Outline

- **What Dareda is:** what it does, and what it doesn't.
- **Status:** what works today.
- **Setup:** seven steps, about 30 minutes. Most of it is waiting for downloads.
- **Use it:** convert a file, or hear yourself live.
- **Run the tests:** quick and full.
- **Docs map:** which document to read first.
- **Licensing and privacy:** what you may share, and what you may not.
- **If something goes wrong:** the common problems.

## What Dareda is

The name is Japanese for "guess who?".

- **A voice converter for conversation.** Your words stay the same, but the voice is someone else's. It is not a singing app.
- **Offline and real time.** It works in small pieces of sound, so you hear the result a moment later.
- **Built from Beatrice 2.** That is an open project with an MIT license. We call its code "the trainer".
- **A Python package.** Other apps will import it. There is no window to click yet.

The repo has two versions of the same model:

| Version | Where | Job |
| --- | --- | --- |
| The reference | `reference/beatrice_ref/` | Slow, but proven to match the trainer. It uses PyTorch, a large library for neural networks. It never ships. |
| The engine | `src/dareda/` | Small and fast. This is what ships. So far it holds only the noise generator. |

## Status

Updated at the end of every phase. Last update: 2026-12-14.

| Phase | Goal | Status |
| --- | --- | --- |
| 0 | Set up the project and check licenses | Done |
| 1 | Convert one whole file, as a trusted answer to compare with | Done |
| 2 | Convert in small pieces, live | Built. In review. |
| 3 | Read the model files that the trainer writes | Not started |
| 4 | Build the real engine, without PyTorch | Not started |
| 5 | One simple Python class for other apps | Not started |
| 5b | A desktop app with a menu of voices | Not started |
| 6 | Make it fast | Not started |
| 7 | Pack it for offline use | Not started |

**What works today:** the reference converts files and live speech. The shipped engine does not convert anything yet.

## Setup

You need Windows 10 or 11, about 10 GB of free space, internet for the downloads, and access to the private GitHub repo `Cvio/dareda`.

Do the steps in order. Each one says how to know that it worked.

### Step 1: Install Git and uv

*Git* downloads the code and keeps its history. *uv* installs Python and every package for you, so you don't need to install Python yourself.

Open **PowerShell** from the Start menu, and run these two lines:

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

Now close PowerShell, and open **Git Bash** from the Start menu. Use Git Bash for everything from here on.

```bash
git --version
git lfs version
uv --version
```

**It worked if** you see three version numbers.

### Step 2: Get the code

Pick a folder for your projects, go there, and run this. A browser window may ask you to sign in to GitHub.

```bash
git clone https://github.com/Cvio/dareda.git
cd dareda
```

**It worked if** `ls` shows `README.md`.

Stay in this `dareda` folder for all of the next steps.

### Step 3: Install Python and the packages

```bash
uv sync
```

This makes a folder named `.venv` with the right Python and every package. It downloads several hundred MB the first time.

**It worked if** this prints `0.1.0`:

```bash
uv run python -c "import dareda; print(dareda.__version__)"
```

`uv run` means "run this with the project's own Python". Put it before every Python command.

### Step 4: Get the trainer

The trained model files live in the trainer's own repo. We always use one exact version of it, called the *pinned commit*. The trainer goes next to our folder, never inside it.

The first two lines tell Git not to download the large files yet.

```bash
git lfs install
export GIT_LFS_SKIP_SMUDGE=1
git clone --no-checkout -c core.autocrlf=false https://huggingface.co/fierce-cats/beatrice-trainer ../beatrice-trainer
git -C ../beatrice-trainer checkout f34836de014b86956096878aecb8d3b17feaaa0b
```

**It worked if** the last line says `HEAD is now at f34836d`. A long note about a "detached HEAD" is normal.

### Step 5: Get the model files

This downloads only the three files we need, about 175 MB, and copies them into our folder.

```bash
git -C ../beatrice-trainer lfs pull --include "assets/pretrained/*"
mkdir -p models/pretrained
cp ../beatrice-trainer/assets/pretrained/* models/pretrained/
```

Git ignores the `models` folder, so you can't commit these files by accident.

### Step 6: Check the files

A *hash* is a short code made from a file. If one byte is wrong, the code is different. This checks the trainer copy and the three model files against their published hashes.

```bash
uv run pytest tests/test_upstream_copy.py tests/test_pretrained_models.py -m "not slow"
```

**It worked if** the last line says `passed`, and does not say `skipped`. If it says `skipped`, the model files are not in `models/pretrained/`. Go back to step 5.

### Step 7: Run the quick tests

```bash
uv run pytest -m "not slow"
```

**It worked if** the last line says `passed`, with nothing `failed`. It takes about 3 minutes.

That's it. You're ready.

## Use it

### Hear yourself live

> **Wear headphones.** Through speakers, the converted voice goes back into the microphone and is converted again, louder and louder.

First, see the names of your sound devices:

```bash
uv run python tools/live_demo.py --list-devices
```

Then start the demo with a part of your headset's name. This example fits a device called "Headset":

```bash
uv run python tools/live_demo.py --microphone headset --headphones headset
```

Press Enter to start, and talk. Press Ctrl+C to stop.

- **Name your headphones.** Without `--headphones`, it uses the Windows default, which may be your TV.
- **You hear yourself about 160 ms late.** That is normal for the slow reference.
- **Each run saves a summary** in `models/listening/`. It says if any sound came late or was dropped.
- **Add `--record`** to also save your voice, what you heard, and the same speech converted offline.
- **Add `--speaker 100`** for another voice. `--help` shows all settings.

### Convert a file

The input must be a WAV file with one channel (mono) at 16,000 samples per second.

```bash
uv run python tools/convert.py my_voice.wav converted.wav
```

Add `--streaming` to convert it in small pieces, as the live demo does. The result sounds the same.

No recording yet? Use a test clip:

```bash
uv run python tools/convert.py tests/fixtures/clips/speech.wav converted.wav
```

## Run the tests

| When | Command | Time |
| --- | --- | --- |
| While you work | `uv run pytest -m "not slow"` | About 3 minutes |
| Before a commit | `uv run python tools/run_tests.py commit` | About 16 minutes |
| Before a push | `uv run python tools/run_tests.py push` | About 17 minutes |

- **Why three Python versions?** The app that will use Dareda runs on Python 3.11, and we develop on 3.12. `tools/run_tests.py` tests 3.11, 3.12, and 3.13 side by side. uv downloads the missing ones by itself.
- **The main idea of the tests:** live conversion in small pieces must give the same sound as converting the whole file at once.

## Docs map

Read the first three in this order. Look into the others when you need them.

| Read | Document | What it tells you |
| --- | --- | --- |
| 1st | [docs/PLAN.md](docs/PLAN.md) | What we build in each phase, and why. It ends with a word list. |
| 2nd | [docs/PROGRESS.md](docs/PROGRESS.md) | What is done, what we measured, and what is next. |
| 3rd | [CLAUDE.md](CLAUDE.md) | The rules for working here, and facts about the trainer's code. It is written for the AI assistant, and is useful for people too. |
| Look up | [docs/DECISIONS.md](docs/DECISIONS.md) | Every choice, with its reason. Check here before you change one. |
| Look up | [docs/LICENSES.md](docs/LICENSES.md) | What each file's license is, and whether we may ship it. |
| Look up | [docs/NOISE_SPEC.md](docs/NOISE_SPEC.md) | How the noise generator works, exactly. |

Three rules to know on your first day:

- **Never edit `reference/upstream/`.** It is an untouched copy of the trainer.
- **Never import PyTorch in `src/dareda/`.** A test checks this.
- **Write the test first.** See it fail, then write the code.

## Licensing and privacy

- **The trainer and its models** are MIT licensed. Our copy of the license is [reference/upstream/LICENSE](reference/upstream/LICENSE).
- **Dareda has no license of its own yet.** Don't share it outside the team. Ask Ash first.
- **Never commit or share a voice model of a real person,** or a recording of one. Keep them in `models/`, which Git ignores.
- **Dareda never uses the internet while it runs.** Your voice stays on your computer. Only the setup downloads things.

## If something goes wrong

| Problem | What to do |
| --- | --- |
| `uv` or `git lfs` is "not found" | Close Git Bash and open it again. If that doesn't help, repeat step 1. |
| `Repository not found` when cloning | Your GitHub account has no access yet. Ask Ash. |
| Tests say `skipped` | The model files are missing. Repeat step 5. |
| A hash test fails | A download was cut off. Delete `models/pretrained/`, then repeat step 5. |
| The model files are tiny, about 130 bytes | Git LFS skipped them. Repeat step 5, starting with the `lfs pull` line. |
| The demo says several devices match | Use the number from `--list-devices` instead of the name. |
| You hear an echo that gets louder | The sound comes out of speakers. Press Ctrl+C, and choose your headphones. |
| You hear nothing | Look at the level in the demo. If it stays at -120 dB, it is the wrong microphone, or Windows blocks it: Settings, Privacy & security, Microphone. |
