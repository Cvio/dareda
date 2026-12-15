# How Dareda works

## BLUF

Dareda hears your voice in 10 ms pieces. It keeps what you say and how high you say it, and drops what makes it sound like you. Then a vocoder builds the same speech again, in another voice.
This page is for readers who know how neural models work. It describes what is built and tested today, and marks the rest as planned.

## Outline

- **The flow:** one picture of the whole chain.
- **The parts:** what each one does, in one or two sentences.
- **Noise by position:** how a random part can still repeat exactly.
- **Streaming:** what it means here, and where the 27.5 ms delay comes from.
- **What runs where:** the reference today, the engine later.

## The flow

```mermaid
flowchart LR
    voice["Your voice<br>16 kHz"] --> phone["Phone extractor<br>what you say"]
    phone --> codebook["Codebook<br>of the target voice"]
    voice --> pitch["Pitch estimator<br>how high, how loud"]
    codebook --> join["Join"]
    pitch --> join
    settings["Target voice,<br>pitch shift,<br>formant shift"] --> join
    join --> vocoder["Vocoder"]
    noise["Noise by position"] --> vocoder
    vocoder --> out["New voice<br>24 kHz"]
```

Every arrow carries one set of numbers for each *frame*: 10 ms of sound. That is 160 samples going in, at 16 kHz, and 240 coming out, at 24 kHz.

## The parts

The model design and its weights come from the Beatrice 2 trainer. Dareda runs them with its own streaming code.

| Part | What it does |
| --- | --- |
| **Phone extractor** | Turns sound into *phone features*: numbers that describe which speech sound is being made, such as "ah" or "s". It is a stack of 20 convolution blocks with causal self-attention, which looks back up to 8 seconds. |
| **Codebook** | Each target voice has 512 typical phone features, learned from its own recordings. Every frame's features are swapped for the average of the 4 nearest ones. This pulls the features toward the target voice. |
| **Pitch estimator** | Finds how high your voice is in each frame. It picks one of 447 steps, 96 per octave, from 55 Hz up. It also measures how loud each frame is. |
| **Join** | Adds the phone features, the pitch, the loudness, the target voice, and the *formant shift* into one input for the vocoder. Pitch shift moves your pitch up or down. Formant shift makes the voice sound bigger or smaller. |
| **Vocoder** | Builds the sound. It places one short pulse at each vocal-fold beat, adds shaped noise for breath and sounds like "s", and filters the result. Its first stage looks 20 ms ahead. |

*Causal* means a frame only uses frames before it, never after. That is what lets the chain run live.

## Noise by position

The vocoder uses random numbers: a random starting phase, and noise. Random numbers would make every run different, so no test could compare two runs.

So we replaced them with *noise by position*. Sample number N always gets the same noise value, whether the audio comes in one piece or in many. [NOISE_SPEC.md](NOISE_SPEC.md) gives the exact rule. It is the first part of the shipped package, in `src/dareda/noise.py`.

## Streaming

*Offline* conversion gets the whole clip at once. *Streaming* gets it in small chunks, as a microphone gives it, and sends each result out as soon as it is ready.

- **Streaming gives the same sound as offline.** Each part remembers just enough of the past between chunks. Tests check this for every part, at chunk sizes of 1, 2, 3, and 7 frames, and at random sizes.
- **Exact means exact.** In float64, the two differ by less than 1e-9. In float32, the limit is 1e-4 of the peak, and 60 dB SNR (D26). *SNR* is how small the difference is compared with the sound.
- **The delay is fixed.** Every converted sample comes out exactly 661 samples (27.54 ms) after its input. It never changes with chunk size or load (D47).

| Where the delay comes from | Output samples | Time |
| --- | --- | --- |
| A frame needs 40 input samples from after its end | 60 | 2.5 ms |
| The vocoder's first stage looks 2 frames ahead | 480 | 20 ms |
| The vocoder's final filter starts half a frame back | 120 | 5 ms |
| One sample held back, to find a pulse at the end of a frame (D44) | 1 | 0.04 ms |
| **Total** | **661** | **27.54 ms** |

In the live demo you hear yourself about 160 ms late. The rest comes from the sound card's buffers and from 40 ms chunks, not from the model.

## What runs where

| | Today | Planned |
| --- | --- | --- |
| **The model** | The PyTorch reference in `reference/torch_ref/`. It is slow, and it never ships. | The engine in `src/dareda/`, with NumPy and ONNX Runtime only (Phase 4). |
| **Which models** | The trainer's pretrained base model | Any model you train with the trainer (Phase 3) |
| **How other apps use it** | Not yet | `dareda.Engine` for live sound, and `dareda.convert_file` for recorded sound (Phase 5) |
| **Speed** | Not tuned for speed. The live demo uses 40 ms chunks, and drops input when it falls behind (D50). | Fast and steady enough for real time (Phase 6) |
| **Install** | This repo, with uv | An offline folder for a USB stick (Phase 7) |

The reference is the trusted answer. Each new version must match it, the same way streaming matches offline. See [PLAN.md](PLAN.md) for the phases.
