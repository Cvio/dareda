# Progress

> **History.** Paths and file names here are from the time of writing, and may have moved since.

## BLUF

Phases 0, 1, and 2 are done: the whole model streams, and a live demo runs it in real time. Phase 3 is next.

## Outline

- **Phase 0 steps:** what is done and what is left.
- **Step 1 notes:** what we built and what is still open.
- **Step 2 notes:** the trainer copy, and a correction to our notes.
- **Step 3 notes:** PyTorch, the loader, and the smoke test.
- **Step 4 notes:** the license list and its tests.
- **Phase 1 steps:** what is done and what is left.
- **Phase 1, step 1 notes:** loading the real weights.
- **Phase 1, step 2 notes:** the noise generator.
- **Phase 1, step 3 notes:** our copies of the two random functions.
- **Phase 1, step 4 notes:** the golden reference, its script, and the test clips.
- **Phase 1, step 5 notes:** the listening check.
- **Phase 2 steps:** what is done and what is left.
- **Goal correction:** singing is not the goal. The history length and silence were measured again on eight speech clips.
- **Phase 2 headroom:** the largest streaming error of each part.
- **Pick margins:** how close the codebook and the pitch came to a different pick.
- **Phase 2, step 1 notes:** causal convolutions.
- **Phase 2, step 2 notes:** ConvNeXt blocks and stacks.
- **Phase 2, step 3 notes:** attention.
- **Phase 2, step 4 notes:** the phone extractor.
- **Phase 2, step 5 notes:** the pitch estimator.
- **Phase 2, step 6 notes:** joining the features.
- **Phase 2, step 7 notes:** the vocoder.
- **Phase 2, step 8 notes:** the whole chain.
- **Phase 2, step 9 notes:** the live demo.

## Phase 0 steps

| Step | Goal | Status |
| --- | --- | --- |
| 1 | Project skeleton, Git rules, decision log | Done, understanding checked |
| 2 | Pinned trainer copy and hash check | Done, understanding checked |
| 3 | PyTorch on the dev machine, plus the smoke test | Done, understanding checked |
| 4 | License list | Done, understanding checked |

## Step 1 notes

- **Built:** `pyproject.toml`, the `dareda` package with a version number, `.gitignore`, and `.gitattributes`.
- **Tested:** 16 tests pass on Python 3.12 and 3.13.
- **Closed later:** the host app uses Python 3.11 (see D2 in `DECISIONS.md`).
- **For step 3:** repeat the no-PyTorch check with the real PyTorch installed. Step 1 used a stand-in module to prove the test can fail.

## Step 2 notes

- **Built:** `reference/upstream/` with four trainer files and `SOURCE.md`. Step 4 added a fifth, `README.md`.
- **Tested:** each file matches the Git ID Hugging Face publishes, and the SHA-256 in `SOURCE.md`. A copy with Windows line endings is rejected.
- **Correction:** `__main__.py` has 170,651 characters, not about 137,000. About 70,000 are unreviewed, not 37,000. `CLAUDE.md` and `PLAN.md` are corrected.
- **For step 3:** the trainer lists `torchaudio` (below 2.9), `tqdm`, `tensorboard`, `soundfile`, and `pyworld` as well as PyTorch and NumPy. Each one we add needs an OK first.

## Step 3 notes

- **Built:** the dev packages, `load_trainer()`, and two smoke tests.
- **Tested:** 23 tests pass on Python 3.12 and 3.13. The trainer builds its model with 20 phone, 9 pitch, and 4 vocoder prenet blocks, as our notes say.
- **Guard proven:** the no-PyTorch test fails when `dareda` imports the real PyTorch.
- **Not tested yet:** the model has random weights and has not converted audio. That is Phase 1.

## Step 4 notes

- **Built:** a license table. On 2026-12-14 it became `docs/LICENSE_REVIEW.md`, a to-check list without judgments (D9).
- **Tested:** every package a `dareda` install brings has a row, and so does every pretrained file.
- **Fixed:** a wrong comment in `upstream.py` about the name `__main__`.
- **Open:** a person's review of the list.
- **For Phase 4:** exported ONNX files need their own rows. Add them to the inventory test.

## Phase 1 steps

| Step | Goal | Status |
| --- | --- | --- |
| 1 | Load the real weights | Done, understanding checked |
| 2 | Noise-by-position generator | Done, understanding checked |
| 3 | Our copies of the two random functions | Done, understanding checked |
| 4 | Convert script and test clips | Done, understanding checked |
| 5 | Listening check and phase review | Done |

## Phase 1, step 1 notes

- **Built:** `load_converter()` in `reference/torch_ref/converter.py`.
- **Tested:** the three downloads match their published hashes. Every weight loads exactly, with none missing or left over.
- **Found:** the trainer's prenet applies dropout even in eval mode. We turn it off (D10).
- **Found:** the speaker codebook is skipped unless `enable_hook()` is called. `load_converter()` calls it, and a test checks it.
- **Skips:** these tests need `models/pretrained/`. They skip, with a message, on a machine without it.
- **Not tested yet:** no audio has been converted.

## Phase 1, step 2 notes

- **Built:** `noise()` and `Stream` in `src/dareda/noise.py`, and `docs/NOISE_SPEC.md`.
- **Tested:** the values match the published SplitMix64 example. Any way of cutting the audio gives the same noise.
- **Fixed:** the no-PyTorch test only imported `dareda` itself. It now imports every module inside it. It also fails if one imports the reference.
- **Also done:** Python 3.11 support, for the host app.
- **For step 3:** define how positions map to output samples, and add it to the spec.

## Phase 1, step 3 notes

- **Built:** `overlap_add()` and `generate_noise()` in `reference/torch_ref/vocoder.py`. Both take their random values as input.
- **Built:** `excitation()` and `starting_phase()` in `src/dareda/noise.py`.
- **Tested:** given the same random values, both copies match the trainer exactly, with no tolerance.
- **Found:** the trainer's `overlap_add` does not repeat exactly. CPU threads add the pulses in a varying order, which moves results by about 3e-8.
- **Cure:** `torch.use_deterministic_algorithms(True)` fixes the order. The tests turn it on. The functions do not.
- **Settled in step 4:** `convert()` always turns that setting on, plus two more (D17).
- **Connected in step 4:** `convert()` runs the whole model with these copies.

## Phase 1, step 4 notes

- **Built:** `convert()` in `reference/torch_ref/convert.py`, the script `tools/convert.py`, and `tools/make_fixtures.py`.
- **Built:** three test clips and their golden outputs in `tests/fixtures/`. Two more were added later (D18). Each golden output has a JSON record of the seed, PyTorch version, and CPU.
- **Tested:** a whole conversion matches the untouched trainer exactly, given the same random values.
- **Tested:** on the wide pitch-range clip, the model hears every pitch from 110 Hz to 880 Hz, and a steady wobble.
- **Found:** output also depended on which kind of CPU core the program started on. `convert()` now turns oneDNN off (D17).
- **Found:** samples left over at the end changed the last 35 ms of output. `convert()` now cuts them off first.
- **For Phase 2:** choose what fills the start of the stream. The facts are in D20.
- **Open:** the test clips hold one Japanese speaker and generated tones. No real conversation has been tested.

## Phase 1, step 5 notes

- **Heard by ear:** speech converts well. The start of the stream is clean.
- **Found by ear:** on the wide pitch-range clip, high notes cut in and out. Speech does not. The numbers are in the notes at the end of `DECISIONS.md`.
- **Lesson:** an average over a whole note hid the drop-outs. Check inside each note, in small steps.
- **Reading fixture differences:** a tiny, even difference on another CPU is rounding. Suspect a bug if it is large, sits in one stretch, or the seed or versions in the records don't match.
- **Open:** pitch on speech (D22).

## Phase 2 steps

This list may change as we learn more.

| Step | Goal | Status |
| --- | --- | --- |
| 1 | Causal convolutions, alone and in a row | Done, understanding checked |
| 2 | ConvNeXt blocks and the four stacks without attention | Done, understanding checked |
| 3 | Attention, and the last two stacks | Done, understanding checked |
| 4 | Phone extractor | Done, understanding checked |
| 5 | Pitch estimator | Done, understanding checked |
| 6 | Feature alignment | Done, understanding checked |
| 7 | Vocoder | Done, understanding checked |
| 8 | The whole chain | Done, understanding checked |
| 9 | Live listening demo, `tools/live_demo.py` (D42), and phase review | Done. Phase 2 closed on 2026-12-14, after the repo cleanup (D53 to D58). |

## Goal correction

- **Dareda is for conversation,** not singing (D37). The docs are corrected.
- **Added:** the test clips `speech_pause_speech.wav` and `low_speech.wav`.
- **Tested once on all seven new clips:** the phone extractor and pitch estimator match offline, and no pick changes. Only `low_speech` was added, because it has by far the tightest pitch picks.
- **Settled:** 8 s of history stays (D38). Skipping silence is a low-priority Phase 5 option (D39).
- **Checked on eight speakers' clips:** 4 s and 8 s score the same, and the long-pause effect is smaller than on the first clip.

## Phase 2 headroom

The largest difference seen between streaming and offline. The limits are in D26. The last digits can change a little between runs.

| Part | float64 error (limit 1e-9) | float32 error | float32 limit | float32 SNR (at least 60) |
| --- | --- | --- | --- | --- |
| One convolution | 2.4e-15 | 2.4e-6 | 3.4e-4 | 129 dB |
| 3 convolutions in a row | 6.7e-16 | 4.8e-7 | 7.1e-5 | 127 dB |
| 6 convolutions in a row | 1.7e-16 | 1.0e-7 | 2.8e-5 | 134 dB |
| One ConvNeXt block | 1.3e-15 | 9.5e-7 | 5.1e-4 | 144 dB |
| Pitch estimator stack (real) | 2.2e-14 | 1.4e-5 | 5.4e-4 | 117 dB |
| Vocoder pulse shapes stack (real) | 7.1e-14 | 4.6e-5 | 1.5e-2 | 135 dB |
| Vocoder noise levels stack (real) | 3.4e-13 | 9.2e-5 | 2.0e-2 | 132 dB |
| Vocoder post-filter stack (real) | 3.6e-14 | 1.5e-5 | 5.1e-3 | 137 dB |
| Self-attention | 3.3e-16 | 1.8e-7 | 1.2e-4 | 137 dB |
| Phone extractor stack (real) | 2.2e-15 | 5.4e-6 | 1.2e-4 | 116 dB |
| Phone extractor stack, full 8 s history (real) | 2.0e-15 | 1.4e-6 | 1.2e-4 | 127 dB |
| Vocoder prenet stack (real) | 5.0e-14 | 2.6e-5 | 7.6e-4 | 119 dB |
| Phone extractor, samples in (real) | 3.1e-16 | 6.0e-7 | 1.9e-5 | 116 dB |
| Phone extractor, first 5 frames (real) | 1.3e-16 | 8.2e-8 | 9.6e-6 | 123 dB |
| Phone extractor, after the codebook (real) | 0 | 0 | 3.7e-5 | Identical |
| Pitch input features and energy | 0 | 0 | 4.7e-5 | Identical |
| Pitch scores, samples in (real) | 4.7e-14 | 3.1e-5 | 1.8e-3 | 123 dB |
| Pitch scores, first 5 frames (real) | 2.1e-14 | 1.1e-5 | 1.0e-3 | 120 dB |
| Pitch output features (real) | Float32 only | 2.7e-6 | 3.6e-5 | 105 dB |
| Joined features, samples in (real) | 1.1e-14 | 6.7e-6 | 1.4e-3 | 141 dB |
| Joined features, first 10 frames (real) | 3.6e-15 | 4.3e-6 | 5.2e-4 | 135 dB |
| Vocoder pitch in Hz (real) | Float32 only | 0 | Must be identical (D43) | Identical |
| Vocoder, features in (real) | 3.2e-15 | 4.0e-6 | 4.2e-5 | 116 dB |
| Vocoder, first 10 frames (real) | 2.0e-15 | 5.1e-8 | 2.4e-7 | 97 dB |
| Whole chain, samples to samples (real) | 3.7e-15 | 3.1e-6 | 3.2e-5 | 107 dB |
| Whole chain, 69 s of speech (real) | Float32 only | 1.9e-6 | 4.6e-5 | 120 dB |

Each row compares with its own limit, because the loudest value differs. Rows marked "real" use the real weights and inputs from real conversions. The others use random weights.

## Pick margins

A pick flips when rounding uses up 100% of a frame's gap. D33 says how to judge a flip.

### Codebook

The codebook averages the 4 entries nearest to each frame. If rounding closes the gap between the 4th and 5th nearest, a pick flips. These are for speaker 0 with the full 8 s history.

| Clip | Smallest gap | Largest share of a frame's gap that float32 rounding used up |
| --- | --- | --- |
| Speech | 2.5e-6 | 7.1% |
| Low speech | 1.1e-4 | 0.8% |
| Sung scale | 2.1e-5 | 0.3% |
| Silence, then voice | 2.4e-5 | 2.3% |
| Speech, pause, speech | 2.5e-6 | 2.4% |

- **What Phase 4 has to beat:** a pick flips at 100%. So ONNX Runtime's rounding can be about 14 times larger than streaming's before a flip on these clips.
- **This share moves between runs:** speech used 2.4%, 7.1%, and 4.8% with three, four, and five clips side by side. The table keeps the worst. Grouping changes the rounding a little.
- **Open question for Phase 4:** D33.

### Pitch

The trainer picks the best group of 4 neighboring pitches, then the best pitch inside it. The gap is the smaller of the two ways to get another pitch, as a share of the winner's chance.

| Clip | Smallest gap | Largest share of a frame's gap that float32 rounding used up |
| --- | --- | --- |
| Speech | 6.5e-4 | 0.7% |
| Low speech | 4.8e-5 | 16% |
| Sung scale | 1.6e-3 | 0.2% |
| Silence, then voice | 3.3e-4 | 0.7% |
| Speech, pause, speech | 2.4e-4 | 1.7% |

- **What Phase 4 has to beat:** on low speech, ONNX Runtime's rounding can be about 6 times larger than streaming's before a pitch pick flips.
- **Groups often nearly tie,** by as little as 1.5e-9. That is harmless when both groups hold the same best pitch, so those ties are not counted.

## Phase 2, step 1 notes

- **Built:** `StreamingConv` and `StreamingChain` in `reference/torch_ref/streaming.py`. They cover both convolution classes in the trainer.
- **Built:** the matching check in `tests/matching.py`, which also prints the largest errors.
- **Confirmed:** the history and lookahead formula in `CLAUDE.md`, for every causal convolution shape in the model.
- **Found:** a layer's warm-up frames pollute the memory of the layers after it. They are now silenced (D28).

## Phase 2, step 2 notes

- **Built:** `StreamingBlock` and `StreamingStack` in `reference/torch_ref/streaming.py`. Blocks with attention are refused for now.
- **Tested:** the four real stacks without attention match offline, on both clips, at every chunk size. The pitch estimator's stack is 1 frame late. The vocoder's three are 0 frames late.
- **Memory:** a block's only state is its convolution's state.
- **Tightest in this step:** the pitch estimator's stack, at about 3% of its float32 limit.
- **Slower tests:** these add about 75 seconds to the full run.

## Phase 2, step 3 notes

- **Built:** `StreamingAttention`, and attention inside `StreamingBlock` and `StreamingStack`.
- **Built:** `convert()` can limit its history, so streaming has a fair offline twin.
- **Tested:** the phone extractor's 20 blocks and the vocoder prenet's 4 match offline, on both clips, at every chunk size. One test streams 13.7 s, past the full 8 s history.
- **Delays:** the phone extractor's stack is 0 frames late. The prenet's stack is 2 frames late.
- **Found:** on the wide pitch-range clip, history strongly affects drop-outs on high notes (D30). For speech, see D38.
- **Tightest so far:** the phone extractor's stack, at about 5% of its float32 limit.
- **Confirmed by listening,** on the wide pitch-range clip: 8 s sounds the same as unlimited (D30).
- **For Phase 4:** a plain softmax over nothing gives NaN. Our attention lets every frame see itself, so that cannot happen.

## Phase 2, step 4 notes

- **Built:** `StreamingFrontEnd` and `StreamingPhoneExtractor` in `reference/torch_ref/streaming.py`.
- **Tested:** all three clips match offline, from frame 0, at every chunk size. The codebook's picks never change.
- **Delay:** exactly 40 samples after a frame ends. One sample more or less does not match (D32).
- **Trap found:** the trainer keeps the phone extractor and pitch estimator in a plain dictionary. So `converter.to(float64)` skips them without a warning. A test must convert them itself, and check the type of the output.

## Phase 2, step 5 notes

- **Built:** `reference/torch_ref/pitch.py`, our copy of the trainer's pitch feature code. It equals the trainer's to the last bit.
- **Built:** `StreamingPitchFeatures` and `StreamingPitchEstimator`.
- **Tested:** all three clips match offline from frame 0, at every chunk size. The picked pitch is the same in every frame.
- **Delays:** energy is ready 200 samples after a frame ends, and pitch 360. One grid shift serves them and the phone extractor (D32).
- **Trap handled:** one feature compares each frame with the one before. The warm-up frame before frame 0 already holds real audio, so its spectrum is stored as nothing.
- **Deliberate change:** very loud audio no longer crashes (D34).
- **For step 8:** the trainer's `sample_pitch` only works in float32. The whole chain in float64 needs a way around that.
- **Faster test runs:** `tools/run_tests.py` runs the three Python versions side by side (D36).

## Phase 2, step 6 notes

- **Built:** `StreamingJoin` in `reference/torch_ref/join.py`. Samples go in, and the vocoder's input comes out.
- **Built:** `convert()` takes `pitch_shift`, `formant_shift`, and `silent_start`.
- **Tested against the trainer:** what its own `forward()` hands to the vocoder, at every chunk size, for four mixes of settings. They include +12 and -12 semitones of pitch, and formant shifts of +2, -1.5, and +0.5.
- **Tested by sound:** +12 semitones doubles the pitch of a 150 Hz tone, and -12 halves it. A higher formant shift makes a brighter sound.
- **Nothing to remember:** when a phone frame is ready, the energy from 1 frame before and the pitch from 2 frames before are ready too. Those are the ones the trainer joins.
- **No added delay:** the features are ready 40 samples after a frame ends, the same as the phone extractor alone (D40).
- **Float64:** the trainer's pitch pick works in float64 when PyTorch's default type is float64. The tests set it. This closes the note from step 5.
- **Test length:** most of these tests use the first 3 seconds of each clip. One test for each number type uses whole clips.

## Phase 2, step 7 notes

- **Built:** `StreamingVocoder` in `reference/torch_ref/streaming_vocoder.py`. Joined features go in, and 24 kHz audio comes out.
- **Tested against the trainer's own vocoder,** at every chunk size, in float64 and float32. The float64 test covers the final filter too (D45).
- **What it remembers:** the pitch cycle, the newest pulse shape and filter, and the unfinished ends of the pulses, the noise, and the filtered sound.
- **Delay:** exactly 601 output samples (D44).
- **No drift:** on 69 seconds of speech, from samples to samples, the largest error was 3.2e-6 in the first third and 3.5e-6 in the last (-12 semitones: 4.0e-6 and 4.4e-6). The pitch table made this possible (D43).
- **Bug found by the long stream:** at a low pitch, a 10 ms chunk can hold no pitch mark, and PyTorch's FFT crashes on nothing. Fixed, with its own small test. The five-clip batch had hidden it, because one clip always had a mark.
- **Lesson:** a batch can hide what one stream does. Test one stream alone, in the smallest chunks.
- **For Phase 4:** check that the engine also handles a chunk without marks.
- **Heard by ear:** a developer's own voice converts well, with a slight robotic tone (D46).

## Phase 2, step 8 notes

- **Built:** `StreamingConverter` in `reference/torch_ref/streaming_converter.py`. 16 kHz samples go in, and 24 kHz samples come out.
- **Built:** `stream_clip()`, and `tools/convert.py --streaming`. Both stream a whole file, and add the silence at the end by themselves (D48).
- **Tested against the trainer's untouched model,** at every chunk size, in float64 and float32, with four mixes of voice and shifts. This closes the float64 note from step 5.
- **Delay:** exactly 661 output samples. One sample more or less does not match (D47).
- **Mistake found by the test:** the first version was 841 samples late. Every part was right, but the chunks ended in the wrong place.
- **Lesson:** measure a delay the way the host sees it, with chunks cut the way the host cuts them.
- **Moved:** the 69-second test now runs through the new class. The largest error was 1.3e-6 in the first third and 1.4e-6 in the last (-12 semitones: 1.3e-6 and 1.7e-6).
- **Chunks must be whole frames of 160 samples.** Smaller ones come in Phase 5.

## Phase 2, step 9 notes

- **Built:** `tools/live_demo.py`, and its loop in `reference/torch_ref/live.py`.
- **Keeps up in real time:** yes, in 40 ms chunks. One minute on a real sound card had an RTF of 0.65, no drops, and no late chunks. It used a virtual audio cable, so it heard almost no sound.
- **In 10 ms chunks it does not:** the RTF was 1.88, and about half of the input was dropped. The delay stayed small, as planned.
- **Expected total delay:** about 160 ms. The readout can be 10 to 20 ms higher, because the sound card delivers in blocks.
- **Found:** the trainer works out some weights again on every call. Preparing them once roughly halves the time in 10 ms chunks (D49).
- **Found by breaking the code on purpose:** four holes in the loop's tests, now closed.
- **Heard by ear** on a headset, speaker 0: a different voice, a very small delay, steady, and the last word came out after Ctrl+C. Overall good. There were very slight pops, like light static.
- **The pops:** our live path adds none in our test, and `convert()` gives the same sound offline. The model's unsteady pitch in quiet parts is the likely cause, but it is not proven (D52).
- **Added after that:** each run saves its summary in `models/listening/`. `--record` also saves the voice, the live output, and an offline conversion.
- **`convert()` can now use any speaker.** Its default stays 0, so the golden files did not change.
- **Found:** one pitch pick flipped on real speech between two math settings. After that frame, the samples never match again, although the sound is as good. The note is in D33, for Phase 4.
- **On the development laptop:** Windows plays sound through the TV by default. So the demo needs `--headphones headset`.

## Phase 3 steps

| Step | What | Status |
| --- | --- | --- |
| 1 | Read `phone_extractor.bin` back exactly, in `src/dareda/model_folder.py` | Done |
| 1b | Check what each phone extractor array means, by its output | Done |
| 2 | Read `pitch_estimator.bin`, and check it by its output | Done |
| 3 | Read `waveform_generator.bin`, and check it by its output | Done |

## Phase 3, step 1 notes

- **Read first:** the whole export path of the trainer. The export block is near line 4,430 of `__main__.py`. Each part merges its weights in float32, is rounded to float16, and is dumped (D59).
- **What the files hold:** raw float16 numbers, with no names or shapes. So `model_folder.py` writes each file's layout down, in the trainer's `dump()` order.
- **Not every weight is in its part's file.** The codebooks are in `speaker_embeddings.bin`. The vocoder's cross-attention keys and values are in `embedding_setter.bin`.
- **How the test knows the truth:** the trainer's own `dump_params` is wrapped, so every array it writes is recorded. Our reader must return the same arrays, bit for bit, in the same order.
- **Found by breaking the code on purpose:** names could be swapped between arrays of the same shape, and no test noticed. A second test now checks each name against the trainer's own parameter.
- **The loader runs in 0.3 s** for the phone extractor, and needs no PyTorch.

## Phase 3, step 1b notes

- **Why:** step 1 proved we read the bytes, not what they mean. If a trainer wrote the attention heads in another order, all of its tests would still pass.
- **Built:** `reference/torch_ref/from_folder.py` builds the trainer's phone extractor from the arrays our loader read. It undoes how the trainer packs the attention inputs.
- **Found:** against the plain float16 golden, one clip was 1.3 times over the D26 float32 limit. The cause is the trainer's second rounding of query and key. No loader could match the plain golden exactly.
- **Decided:** the golden includes that second rounding, made by the trainer's own dump code (D59). Then the match is exact, bit for bit.
- **Found by breaking the code on purpose:** two heads swapped in one block, all heads reversed, no transpose, the wrong scale, and scaled values. The exact check caught all five. A head swap moves the output by about 10% of its peak.

## Phase 3, step 2 notes

- **Shared layout first (D64):** `convnext_stack_layout()` now lists one ConvNeXt stack. Step 1's tests passed unchanged after the move.
- **Built:** `pitch_estimator_layout()` and `read_pitch_estimator()`. The reference builder `pitch_estimator_from_arrays()` sets the folded scales back to 1.
- **Exact (D65):** the raw pitch logits match the plain float16 golden bit for bit, on all five clips. The pitch estimator has no attention, so the trainer rounds nothing twice.
- **Found by breaking the code on purpose (8 of 8 caught):** 8 blocks, kernel 31, embed kernel 1, the two input kinds in swapped order, embed names swapped, the pre-scale or post-scale applied twice, and attention added.
- **Rule added (D66):** pytest results are never piped. Use `tools/run_tests.py` before a commit.

## Phase 3, step 3 notes

- **Shared layout first (D64):** `convnext_stack_layout()` gained `attention` ("self", "cross", or none) and `norms`. Steps 1 and 2's tests passed unchanged.
- **Built:** `waveform_generator_layout()` and `read_waveform_generator()`. The reference's `load_waveform_generator()` puts the arrays into the trainer's converter. It first sets every waveform generator weight to NaN, so a missed array shows.
- **Found (D67):** a merged weight-standardized layer standardizes its weight again in the trainer's `forward()`. That gives NaN. The file means plain layers, so the golden runs them plain.
- **Exact:** with the golden's speaker parts on both sides, and the same phones, pitch, and noise, all five clips match bit for bit. The cross-attention query is rounded twice, made by the trainer's own `CrossAttention.dump` (D59).
- **Found by breaking the code on purpose (9 of 9 caught):** cross-attention heads swapped, query left scaled, standardizing again, a scale or norm left in, norms in the wrong stacks, 3 prenet blocks, and two same-shaped arrays in swapped order. Six were caught only by the output check.
- **Plan:** an end-to-end check of every part, before the phase review, is now in `docs/PLAN.md`.
