# Noise Spec

## BLUF

Dareda's noise depends only on a seed, a stream, and a position. The same three inputs always give the same value, so offline, streaming, and the shipped engine all use identical noise.

## Outline

- **Inputs:** seed, stream, and position.
- **Recipe:** how the three inputs become one value.
- **Streams:** why each kind of randomness has its own block of positions.
- **Example values:** numbers to check a new version against.
- **Positions in the vocoder:** which value each frame and output sample uses.
- **Code:** where the one copy lives.

## Inputs

| Input | Meaning | Range |
| --- | --- | --- |
| Seed | Picks one whole set of noise | 0 to 2^64 - 1 |
| Stream | Which kind of randomness | See "Streams" |
| Position | Which value in the stream | 0 to 2^62 - 1 |

## Recipe

The recipe is SplitMix64, a published random number generator. All math uses unsigned 64-bit integers and wraps around at 2^64.

`^` means exclusive or. `>>` means shift right.

1. `p = stream * 2^62 + position`
2. `z = seed + (p + 1) * 0x9E3779B97F4A7C15`
3. `z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9`
4. `z = (z ^ (z >> 27)) * 0x94D049BB133111EB`
5. `z = z ^ (z >> 31)`
6. `value = (z >> 40) / 2^24`

Step 6 keeps the top 24 bits. The result is at least 0 and always below 1. A float32 stores it exactly, so float32 and float64 code see the same noise.

This generator is not for security.

## Streams

| Stream | Number | Used for |
| --- | --- | --- |
| Aperiodic | 0 | The breathy noise |
| Phase | 1 | The starting phase of the pitch pulses |

- Each stream owns its own block of 2^62 positions. SplitMix64 gives every position its own internal value, so two streams never share one.
- At 24,000 samples per second, one block lasts about six million years.
- A position outside its block is an error.

## Example values

Multiply a value by 2^24 to get these whole numbers.

| Seed | Stream | Positions | Values times 2^24 |
| --- | --- | --- | --- |
| 0 | Aperiodic | 0, 1, 2 | 14819496, 7239838, 443485 |
| 0 | Phase | 0, 1, 2 | 43600, 12412772, 16499146 |

The published SplitMix64 example uses seed 1234567. Its first value after step 5 is 6457827717110365317. Source: https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64

## Positions in the vocoder

Position 0 is the first random value the trainer draws. All numbers below count from the start of the stream, at 24 kHz. One frame is 240 samples.

| You have | Aperiodic position |
| --- | --- |
| Frame F | Starts at `F * 240`. Its window covers 480 values, up to `F * 240 + 479`. |
| Final output sample N | `N + 120` |

- **Why 480 values:** each frame's window covers two hops, so neighboring frames overlap. A run of frames needs `(frames + 1) * 240` values. This is the trainer's extra hop.
- **Why 120:** the vocoder's last filter drops the first 120 samples. `generate_noise` can trim too, by its `delay`, but the vocoder uses a delay of 0.
- **What the 120 means:** it says which raw value lines up with an output sample. The windows and the last filter also mix in nearby values.
- **Raw noise range:** the vocoder uses `value - 0.5`, so it runs from -0.5 up to 0.5.
- **Starting phase:** position 0 of the phase stream. Nothing else uses that stream.

Example: frames 50 to 52 use positions 12000 to 12959. That is 4 hops for 3 frames.

## Code

- The only copy is `src/dareda/noise.py`. The reference imports it.
- `excitation()` gives the raw noise for a run of frames. `starting_phase()` gives the starting phase.
- The tests are in `tests/offline/test_noise.py`.
