# License review list

**Status: to be checked by a person. Claude never makes license judgments.**

## BLUF

This is a to-check list. It says what each item is, where it is, and what its source says.
Nobody has checked any of it yet, and this file draws no conclusions.

## Outline

- **How to use this list:** what each column means.
- **The trainer and our code:** what we copied, and what we wrote.
- **Model files:** the three files we download.
- **Training datasets:** what the models learned from.
- **Test audio:** clips and converted outputs.
- **Packages that ship:** what installing `dareda` brings.
- **Dev-only tools:** used on the dev machine.
- **Not here yet:** things that later phases will add.

## How to use this list

- **What its source says:** copied or linked from the source, and **unverified**. It is not our opinion.
- **License text in the repo:** whether a file with the full text is in this repo.
- **New package or model file?** Add a row. `tests/rules/test_license_review.py` fails if one is missing.
- **Never write a conclusion here.** A person checks each item from its original source.

## The trainer and our code

| Item | Where it is | What its source says (unverified) | License text in the repo? |
| --- | --- | --- | --- |
| Trainer code | `reference/upstream/` | Its [README](https://huggingface.co/fierce-cats/beatrice-trainer) starts with `license: mit`. Its `pyproject.toml` says `license = "MIT"`. | Yes: `reference/upstream/LICENSE` |
| Our code adapted from the trainer | `reference/beatrice_ref/vocoder.py` and `pitch.py` | Same source as the trainer code | Yes: `reference/beatrice_ref/LICENSE-beatrice-trainer` |
| Our other reference code, which follows the trainer's steps | `reference/beatrice_ref/` | Written by us. Comments name the trainer lines it follows. | Same file as above |
| SplitMix64 noise recipe | `src/dareda/noise.py` | Written by us from a [published recipe](https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64) | No |
| Dareda itself | The whole repo | None chosen | No |

## Model files

All three come from `assets/pretrained/` in the [trainer repo](https://huggingface.co/fierce-cats/beatrice-trainer), at the pinned commit. They are in `models/pretrained/`, which Git ignores.

The trainer's README has a License section that covers "source code and pretrained models" (our translation) and names the MIT License. That is the source for all three rows.

| Item | Where it is | What its source says (unverified) | License text in the repo? |
| --- | --- | --- | --- |
| `122_checkpoint_03000000.pt`: phone extractor | `models/pretrained/` | See above | Only the trainer's `LICENSE` |
| `104_3_checkpoint_00300000.pt`: pitch estimator | `models/pretrained/` | See above | Only the trainer's `LICENSE` |
| `151_checkpoint_libritts_r_200_02750000.pt.gz`: base voices | `models/pretrained/` | See above | Only the trainer's `LICENSE` |

## Training datasets

The trainer's `assets/README.md` names these four as training data for the pretrained models. None of them is in this repo.
The notes about terms were read from each page on 2026-12-12.

| Item | Where it is | What its source says (unverified) | License text in the repo? |
| --- | --- | --- | --- |
| VocalSet | [Zenodo](https://zenodo.org/records/1193957) | Its page names CC BY 4.0 | No |
| LibriTTS-R | [OpenSLR](https://www.openslr.org/141/) | Its page names CC BY 4.0 | No |
| DNS-Challenge | [GitHub](https://github.com/microsoft/DNS-Challenge) | Its README lists several licenses | No |
| ReazonSpeech | [Hugging Face](https://huggingface.co/datasets/reazon-research/reazonspeech) | Its page asks users to agree to use it only for the purpose of Article 30-4 of Japan's Copyright Act | No |

## Test audio

The trainer's `assets/README.md` says its test clips are a subset of [Common Voice](https://commonvoice.mozilla.org), and names CC0 for the original data. It also says the sentences come from [Aozora Bunko](https://www.aozora.gr.jp) texts whose copyright has expired.

| Item | Where it is | What its source says (unverified) | License text in the repo? |
| --- | --- | --- | --- |
| `speech.wav`: Common Voice `ja_38833628` | `tests/fixtures/clips/` | See above | No |
| `low_speech.wav`: Common Voice `ja_38898180` | `tests/fixtures/clips/` | See above | No |
| The seven extra Common Voice clips we measured with: `ja_38843402`, `ja_38852485`, `ja_38853932`, `ja_38864552`, `ja_38878413`, `ja_38898180`, `ja_38925334` | Outside this repo, in the trainer download. Only `ja_38898180` was copied in, as `low_speech.wav`. | See above | No |
| `silence_then_voice.wav` and `speech_pause_speech.wav` | `tests/fixtures/clips/` | Made by us from `speech.wav`, with silence added | No |
| `sung_scale.wav`: generated tones | `tests/fixtures/clips/` | Made by our own script, `tools/make_fixtures.py` | No |
| Golden outputs: the five clips after conversion | `tests/fixtures/golden/` | Made by us with the three model files above | No |

## Packages that ship

Installing `dareda` brings these. The notes are what each installed package says about itself. The license texts come inside each package, not in this repo.

| Item | Where it is | What its source says (unverified) | License text in the repo? |
| --- | --- | --- | --- |
| `numpy` | [PyPI](https://pypi.org/project/numpy/) | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | No |
| `onnxruntime` | [PyPI](https://pypi.org/project/onnxruntime/) | `MIT License` | No |
| `flatbuffers`, needed by ONNX Runtime | [PyPI](https://pypi.org/project/flatbuffers/) | `Apache 2.0` | No |
| `packaging`, needed by ONNX Runtime | [PyPI](https://pypi.org/project/packaging/) | `Apache-2.0 OR BSD-2-Clause` | No |
| `protobuf`, needed by ONNX Runtime | [PyPI](https://pypi.org/project/protobuf/) | `BSD-3-Clause` | No |

## Dev-only tools

These are in the dev group of `pyproject.toml`. A `dareda` install does not bring them.

| Item | Where it is | What its source says (unverified) | License text in the repo? |
| --- | --- | --- | --- |
| `torch` | [PyPI](https://pypi.org/project/torch/) | `BSD-3-Clause` | No |
| `torchaudio` | [PyPI](https://pypi.org/project/torchaudio/) | `BSD License` | No |
| `soundfile` | [PyPI](https://pypi.org/project/soundfile/) | `BSD 3-Clause License`. It also carries `libsndfile`, with its own `COPYING` file. | No |
| `pyworld` | [PyPI](https://pypi.org/project/pyworld/) | Nothing in its package details. It has a `LICENSE` file inside. | No |
| `tqdm` | [PyPI](https://pypi.org/project/tqdm/) | `MPL-2.0 AND MIT` | No |
| `tensorboard` | [PyPI](https://pypi.org/project/tensorboard/) | `Apache 2.0` | No |
| `pytest` | [PyPI](https://pypi.org/project/pytest/) | `MIT` | No |
| `sounddevice` | [PyPI](https://pypi.org/project/sounddevice/) | `MIT` | No |

These packages bring more packages of their own. `uv.lock` has the full list.

## Not here yet

| Item | Where it is | What its source says (unverified) | License text in the repo? |
| --- | --- | --- | --- |
| Future trained voices | Will be in `models/`, never in Git | To check: the speaker's consent, and the base voices they start from | No |
| Future ONNX exports | Phase 4 | To check: they are made from the model files above | No |
| `PySide6`, one option for the desktop app | [PyPI](https://pypi.org/project/PySide6/) | Not looked up yet | No |
| The official Beatrice engine and VST | [prj-beatrice.com](https://prj-beatrice.com). Not used, and not in this repo. **Keep them out.** | Not looked up yet | No |
