# Progress

## BLUF

Phase 0, steps 1 and 2 are built and their tests pass. Step 3, PyTorch and the smoke test, is next.

## Outline

- **Phase 0 steps:** what is done and what is left.
- **Step 1 notes:** what we built and what is still open.
- **Step 2 notes:** the trainer copy, and a correction to our notes.

## Phase 0 steps

| Step | Goal | Status |
| --- | --- | --- |
| 1 | Project skeleton, Git rules, decision log | Done, understanding checked |
| 2 | Pinned trainer copy and hash check | Built, tests pass |
| 3 | PyTorch on the dev machine, plus the smoke test | Not started |
| 4 | License check | Not started |

## Step 1 notes

- **Built:** `pyproject.toml`, the `dareda` package with a version number, `.gitignore`, and `.gitattributes`.
- **Tested:** 16 tests pass on Python 3.12 and 3.13.
- **Open:** confirm the host app's Python version (see D2 in `DECISIONS.md`).
- **For step 3:** repeat the no-PyTorch check with the real PyTorch installed. Step 1 used a stand-in module to prove the test can fail.

## Step 2 notes

- **Built:** `reference/upstream/` with four trainer files and `SOURCE.md`.
- **Tested:** each file matches the Git ID Hugging Face publishes, and the SHA-256 in `SOURCE.md`. A copy with Windows line endings is rejected.
- **Correction:** `__main__.py` has 170,651 characters, not about 137,000. About 70,000 are unreviewed, not 37,000. `CLAUDE.md` and `PLAN.md` still show the old number.
- **For step 3:** the trainer lists `torchaudio` (below 2.9), `tqdm`, `tensorboard`, `soundfile`, and `pyworld` as well as PyTorch and NumPy. Each one we add needs Ash's OK.
