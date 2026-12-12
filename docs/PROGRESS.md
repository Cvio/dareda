# Progress

## BLUF

Phase 0, step 1 is built and its tests pass. Step 2, the pinned trainer copy, is next.

## Outline

- **Phase 0 steps:** what is done and what is left.
- **Step 1 notes:** what we built and what is still open.

## Phase 0 steps

| Step | Goal | Status |
| --- | --- | --- |
| 1 | Project skeleton, Git rules, decision log | Built, tests pass |
| 2 | Pinned trainer copy and hash check | Not started |
| 3 | PyTorch on the dev machine, plus the smoke test | Not started |
| 4 | License check | Not started |

## Step 1 notes

- **Built:** `pyproject.toml`, the `dareda` package with a version number, `.gitignore`, and `.gitattributes`.
- **Tested:** 16 tests pass on Python 3.12 and 3.13.
- **Open:** confirm the host app's Python version (see D2 in `DECISIONS.md`).
- **For step 3:** repeat the no-PyTorch check with the real PyTorch installed. Step 1 used a stand-in module to prove the test can fail.
