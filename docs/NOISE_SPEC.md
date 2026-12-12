# Noise Spec

## BLUF

Dareda's noise depends only on a seed, a stream, and a position. The same three inputs always give the same value, so offline, streaming, and the shipped engine all use identical noise.

## Outline

- **Inputs:** seed, stream, and position.
- **Recipe:** how the three inputs become one value.
- **Streams:** why each kind of randomness has its own block of positions.
- **Example values:** numbers to check a new version against.
- **Positions in the vocoder:** defined in Phase 1, step 3.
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

Phase 1, step 3 defines this. The rule is already set: aperiodic positions follow absolute output sample numbers. The mapping must include the extra hop and the delay trim in the trainer's `generate_noise`, so offline and streaming line up exactly.

## Code

- The only copy is `src/dareda/noise.py`. The reference imports it.
- The tests are in `tests/test_noise.py`.
