# Licenses

## BLUF

This table says what each file is, its license, and whether we may ship it. Nothing goes into `dist/` without an `OK` here.

## Outline

- **Verdicts:** what `OK`, `ASK FIRST`, and `NO` mean.
- **Python packages:** what a `dareda` install brings.
- **Model files:** what the engine needs at run time, and what it doesn't.
- **Training and test audio:** never shipped.
- **Open question:** one training dataset has special terms.
- **What the release folder must include:** the license texts.

## Verdicts

Each row has two verdicts. *Team* means Ash's own team. *Others* means anyone else, including the public and customers.

| Verdict | Meaning |
| --- | --- |
| OK | May be shipped. |
| ASK FIRST | Don't ship until Ash has checked and logged the answer in `DECISIONS.md`. |
| NO | Never ship. |

This file records what the authors published. It is not legal advice.

## Python packages

Checked on 2026-12-12, from each installed package's own license information.

| Name | What it is | License | Team | Others |
| --- | --- | --- | --- | --- |
| `numpy` | Fast array math | BSD-3-Clause, plus 0BSD, MIT, Zlib, and CC0 parts | OK | OK |
| `onnxruntime` | Runs the neural networks | MIT | OK | OK |
| `flatbuffers` | Needed by ONNX Runtime | Apache 2.0 | OK | OK |
| `packaging` | Needed by ONNX Runtime | Apache 2.0 or BSD-2-Clause | OK | OK |
| `protobuf` | Needed by ONNX Runtime | BSD-3-Clause | OK | OK |
| `sounddevice` | Microphone and headphones for `tools/live_demo.py`. Dev-only, so it never ships. | MIT | NO | NO |

## Model files

The trainer's `README.md` says its source code and pretrained models are released under the MIT License. We keep a copy in `reference/upstream/README.md`.

| Name | What it is | Needed at run time? | License | Team | Others |
| --- | --- | --- | --- | --- | --- |
| `122_checkpoint_03000000.pt` | Phone extractor weights | Yes | MIT | OK | ASK FIRST |
| `104_3_checkpoint_00300000.pt` | Pitch estimator weights | Yes | MIT | OK | ASK FIRST |
| `151_checkpoint_libritts_r_200_02750000.pt.gz` | Base checkpoint. We develop and test with its voices. | Only as a stand-in for a trained voice | MIT | OK | ASK FIRST |
| `trained voice` | A speaker model Ash trains | Yes | Starts from the MIT base checkpoint. The speaker's consent is also needed. | ASK FIRST | NO |

- ONNX files made from these weights carry the same license and the same verdicts.
- A voice model of a real person is never committed and never goes in a shared folder.

## Training and test audio

These come from the trainer's `assets/` folder. The engine doesn't need them.

| Name | What it is | License | Team | Others |
| --- | --- | --- | --- | --- |
| `assets/noise` | Background noise clips | CC BY 4.0, CC0, and CC BY-SA 3.0 parts | NO | NO |
| `assets/ir` | Room-echo clips made by a generator tool | None listed separately | NO | NO |
| `assets/test` | Eight short Japanese speech clips from Common Voice. All eight are downloaded next to this repo, for measuring (D38, D39). Two are copied into it, listed below. | CC0 | NO | NO |
| `tests/fixtures/clips/speech.wav` | One of those clips (`common_voice_ja_38833628`), copied into this repo for tests | CC0 | NO | NO |
| `tests/fixtures/clips/low_speech.wav` | Another one (`common_voice_ja_38898180`), a low voice | CC0 | NO | NO |
| `tests/fixtures/clips/silence_then_voice.wav` | The same clip after one second of silence | CC0 | NO | NO |
| `tests/fixtures/clips/speech_pause_speech.wav` | The same clip with two seconds of silence inside | CC0 | NO | NO |
| `tests/fixtures/clips/sung_scale.wav` | Tones made by our own script | Ours | NO | NO |
| `tests/fixtures/golden` | The five clips, converted with the base checkpoint | Made with the MIT models above | NO | NO |

`NO` here means we have no reason to ship them.

## Open question

The pretrained models were trained on four datasets. `reference/upstream/assets/README.md` lists them.

| Dataset | Terms, checked on 2026-12-12 |
| --- | --- |
| VocalSet | CC BY 4.0 |
| LibriTTS-R | CC BY 4.0 |
| DNS-Challenge | Several licenses, listed in its README |
| ReazonSpeech | Users must agree to use it solely for the purpose of Article 30-4 of Japan's Copyright Act |

The trainer's authors publish the models under MIT. Whether a dataset's terms also reach a model trained on it is a legal question. Until someone qualified answers it, sharing outside the team stays `ASK FIRST`.

## What the release folder must include

- The trainer's `LICENSE` file, because the engine uses its models and follows its code.
- The license files for each Python package. They are already inside each install file.
- Dareda has no license of its own yet. Choose one before sharing it outside the team.
