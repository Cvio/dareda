# Commands

## BLUF

Every script in `tools/`, with all its arguments. Run each one from the repo folder, with `uv run python tools/<name>.py`.
This page is made from each script's `--help` by `tools/make_commands_doc.py`. Don't edit it by hand: a test checks that it matches.

## Outline

- **`fetch_models.py`:** Once, after cloning: download the model files.
- **`convert.py`:** Convert a WAV file with the reference.
- **`live_demo.py`:** Hear your voice converted, live. Wear headphones.
- **`run_tests.py`:** Before a commit or a push: run the tests on every Python version.
- **`make_fixtures.py`:** Only when a test file has to be made again.
- **`make_commands_doc.py`:** After you change a script's arguments: update this page.

## fetch_models.py

Once, after cloning: download the model files.

```text
usage: fetch_models.py [-h] [--folder FOLDER]

Download the three pretrained model files, and check them.

options:
  -h, --help       show this help message and exit
  --folder FOLDER  where to put them (default: models/pretrained/)
```

## convert.py

Convert a WAV file with the reference.

```text
usage: convert.py [-h] [--seed SEED] [--streaming] input output

Convert one 16 kHz mono WAV file.

positional arguments:
  input        a 16 kHz mono WAV file
  output       the 24 kHz WAV file to write

options:
  -h, --help   show this help message and exit
  --seed SEED  picks the noise
  --streaming  convert in 10 ms chunks, as in a live stream
```

## live_demo.py

Hear your voice converted, live. Wear headphones.

```text
usage: live_demo.py [-h] [--list-devices] [--microphone MICROPHONE]
                    [--headphones HEADPHONES] [--chunk-ms CHUNK_MS]
                    [--speaker SPEAKER] [--pitch-shift PITCH_SHIFT]
                    [--formant-shift FORMANT_SHIFT] [--seconds SECONDS]
                    [--record]

Hear your voice converted, live.

options:
  -h, --help            show this help message and exit
  --list-devices        and then stop
  --microphone MICROPHONE
                        a device number, or part of its name
  --headphones HEADPHONES
                        a device number, or part of its name
  --chunk-ms CHUNK_MS   a multiple of 10
  --speaker SPEAKER     the target voice
  --pitch-shift PITCH_SHIFT
                        in semitones
  --formant-shift FORMANT_SHIFT
                        -2 to +2
  --seconds SECONDS     stop by itself after this time
  --record              also save your voice, the live output, and an offline
                        conversion
```

## run_tests.py

Before a commit or a push: run the tests on every Python version.

```text
usage: run_tests.py [-h] {quick,commit,push}

Run the tests on all supported Python versions, side by side (decision D36).

positional arguments:
  {quick,commit,push}

options:
  -h, --help           show this help message and exit
```

## make_fixtures.py

Only when a test file has to be made again.

```text
usage: make_fixtures.py [-h] [--output OUTPUT]

Make the files in tests/fixtures/.

options:
  -h, --help       show this help message and exit
  --output OUTPUT  another folder
```

## make_commands_doc.py

After you change a script's arguments: update this page.

```text
usage: make_commands_doc.py [-h]

Write docs/COMMANDS.md from every script's --help.

options:
  -h, --help  show this help message and exit
```
