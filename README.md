# Dareda (だーれだ)

## BLUF

Dareda changes your voice into another voice while you talk. It runs on your own computer, with no internet.
This page takes you from an empty Windows PC to a converted voice. To see how it works inside, read [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Outline

- **What Dareda is:** what it does, and what it doesn't.
- **Status:** what works today.
- **Quick start:** six steps, 10 to 15 minutes, from an empty PC to a converted clip.
- **Use it:** convert a file, or hear yourself live.
- **If something goes wrong:** the common problems.
- **Privacy and licenses:** what stays on your computer.
- **More to read:** for developers.

## What Dareda is

The name is Japanese for "guess who?".

- **A voice converter for conversation.** Your words stay the same, but the voice is someone else's. It is not a singing app.
- **Offline and real time.** It works in small pieces of sound, so you hear the result a moment later.
- **Two parts.** This repo is the workshop, where we build and test. The `dareda` package is the product: other Python apps will install it, and use `import dareda`.
- **No window to click yet.** A desktop app is planned.
- **Its own engine.** It runs voice models made with the Beatrice 2 trainer, an open voice project by Project Beatrice. We call that code "the trainer", and we thank its authors.

## Status

Updated at the end of every phase. Last update: 2026-12-14.

| Phase | Goal | Status |
| --- | --- | --- |
| 0 | Set up the project | Done |
| 1 | Convert one whole file, as a trusted answer to compare with | Done |
| 2 | Convert in small pieces, live | Done |
| 3 | Read the model files that the trainer writes | Not started |
| 4 | Build the real engine, without PyTorch | Not started |
| 5 | One simple Python class for other apps | Not started |
| 5b | A desktop app with a menu of voices | Not started |
| 6 | Make it fast | Not started |
| 7 | Pack it for offline use | Not started |

**What works today:** a slow development version converts files and live speech. The fast engine that will ship does not convert anything yet.

## Quick start

From an empty Windows PC to a converted voice in 10 to 15 minutes. Most of it is waiting for downloads.

You need Windows 10 or 11, about 5 GB of free space, internet for the setup, and access to the private GitHub repo `Cvio/dareda`.

Do the steps in order. Each one shows what you should see.

### Step 1: Install Git and uv

*Git* downloads the code. *uv* installs Python and every package for you, so you don't need to install Python yourself.

Open **PowerShell** from the Start menu, and run these two lines:

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

Now close PowerShell, and open **Git Bash** from the Start menu. Use Git Bash for everything from here on. Check that both are there:

```bash
git --version
uv --version
```

**You should see** two version numbers, such as `git version 2.47.1.windows.1` and `uv 0.9.18`. Your numbers may differ.

### Step 2: Get the code

Pick a folder for your projects, go there, and run this. A browser window may ask you to sign in to GitHub.

```bash
git clone https://github.com/Cvio/dareda.git
cd dareda
```

**You should see** `Cloning into 'dareda'...` and then `done`. Stay in this `dareda` folder for all of the next steps.

### Step 3: Install Python and the packages

```bash
uv sync
uv run python -c "import dareda; print(dareda.__version__)"
```

The first line makes a folder named `.venv` with the right Python and every package. It downloads several hundred MB.

**You should see** `0.1.0` on the last line.

`uv run` means "run this with the project's own Python". Put it before every Python command.

### Step 4: Get the model files

```bash
uv run python tools/fetch_models.py
```

This downloads three trained model files, about 175 MB, into `models/pretrained/`. The last one is the big one. Its line stays still for a few minutes while it downloads. It checks each one against its published *hash*: a short code made from the file, which changes if one byte is wrong.

**You should see:**

```text
Model files from the trainer, commit f34836d:
  122_checkpoint_03000000.pt ... downloaded, hash OK
  104_3_checkpoint_00300000.pt ... downloaded, hash OK
  151_checkpoint_libritts_r_200_02750000.pt.gz ... downloaded, hash OK
All 3 files are in ...\dareda\models\pretrained
```

Run it again any time. Files that are already right say `already there`.

### Step 5: Convert a sample clip

```bash
uv run python tools/convert.py tests/fixtures/clips/speech.wav models/converted.wav
```

**You should see**, after about 30 seconds:

```text
Wrote models/converted.wav: 5.6 seconds of sound.
```

It goes into `models/`, because Git ignores that folder. Then your sound files can't be committed by accident.

Two warnings about `torchaudio` and `weight_norm` may come first. They come from packages we use, and you can ignore them.

### Step 6: Listen

```bash
start tests/fixtures/clips/speech.wav
start models/converted.wav
```

The first is the original speaker. The second is the same words in another voice. That's it: Dareda works on your PC.

**Next:** convert your own voice, or hear yourself live. See "Use it" below.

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
- **You hear yourself about 160 ms late.** That is normal for now.
- **Each run saves a summary** in `models/listening/`. It says if any sound came late or was dropped.
- **Add `--record`** to also save your voice, what you heard, and the same speech converted offline.
- **Add `--speaker 100`** for another voice. `--help` shows all settings. [docs/COMMANDS.md](docs/COMMANDS.md) lists them for every script.

### Convert a file

The input must be a WAV file with one channel (mono) at 16,000 samples per second.

```bash
uv run python tools/convert.py models/my_voice.wav models/converted.wav
```

Add `--streaming` to convert it in small pieces, as the live demo does. The result sounds the same.

## If something goes wrong

| Problem | What to do |
| --- | --- |
| `uv` is "not found" | Close Git Bash and open it again. If that doesn't help, repeat step 1. |
| `Repository not found` when cloning | Your GitHub account has no access yet. Ask the repo owner. |
| `fetch_models.py` says `FAILED` | Check your internet, then run it again. It only downloads what is missing or wrong. |
| Tests say `skipped`, or a tool can't find a model file | The model files are missing. Repeat step 4. |
| The demo says several devices match | Use the number from `--list-devices` instead of the name. |
| You hear an echo that gets louder | The sound comes out of speakers. Press Ctrl+C, and choose your headphones. |
| You hear nothing | Look at the level in the demo. If it stays at -120 dB, it is the wrong microphone, or Windows blocks it: Settings, Privacy & security, Microphone. |

## Privacy and licenses

- **Your voice stays on your computer.** Dareda never uses the internet while it runs. Only the setup downloads things.
- **Never share a voice model of a real person,** or a recording of one. Keep them in `models/`, which Git ignores.
- **Licenses:** see [docs/LICENSE_REVIEW.md](docs/LICENSE_REVIEW.md). Ask first before you share anything outside the team.

## More to read

| Document | What it tells you |
| --- | --- |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | The parts of the model, streaming, and the delay, with a picture |
| [docs/COMMANDS.md](docs/COMMANDS.md) | Every script, with all its arguments |
| [docs/DEVELOPING.md](docs/DEVELOPING.md) | Start here to change the code: what each file does, and how to run the tests |
| [docs/PLAN.md](docs/PLAN.md) | What we build next, and a word list |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Every choice in one line, and what is still open |
