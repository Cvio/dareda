# Decisions

## BLUF

This log records each project choice and why we made it. Read it before reopening a choice.

## Outline

- **D1, engine language:** Python.
- **D2, Python versions:** 3.12 and 3.13.
- **D3, offline packaging:** a release folder with a wheelhouse.
- **D4, host interface:** the `dareda.Engine` class.

## D1: Engine language

- **Date:** 2026-12-12
- **Decision:** Python, with NumPy and ONNX Runtime at run time. PyTorch is used only on the dev machine.
- **Why:** every developer on the team can read and change it.
- **Backup plan:** if a part won't export to ONNX cleanly, write that part in NumPy.

## D2: Python versions

- **Date:** 2026-12-12
- **Decision:** support 3.12 and 3.13. Develop on 3.12.
- **Why:** NumPy and ONNX Runtime install files are built per Python version. Two versions leave room to upgrade.
- **Assumption to confirm:** the host app's Python version is not known yet. If it differs, change `requires-python` and `.python-version`.

## D3: Offline packaging

- **Date:** 2026-12-12
- **Decision:** a release folder with a wheelhouse (a folder of pre-downloaded Python install files) and `models/`.
- **Why:** it installs with no internet: `pip install --no-index --find-links wheels dareda`.
- **Note:** the wheelhouse must also hold the packages that ONNX Runtime needs. In version 1.32.0 these are `flatbuffers`, `packaging`, and `protobuf`.

## D4: Host interface

- **Date:** 2026-12-12
- **Decision:** one Python class, `dareda.Engine`. It takes and returns float32 mono NumPy arrays.
- **Why:** the host app is Python, so a class is the simplest way in. The same number of samples come out as went in, after a fixed delay.
