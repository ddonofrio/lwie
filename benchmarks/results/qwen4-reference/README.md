# The scalar reference against Splash on Qwen4-35B-A3B

Measured on 24 December 2026 for [issue #48](https://github.com/ddonofrio/lwie/issues/48). [The reference](../../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md) is LWIE's own f32 calculation on the CPU. The question is whether it agrees with Splash by [the fidelity protocol](../../qwen4-fidelity.md), and [QWEN4-14](../../../.agents/investigations/qwen4-14.md) holds the investigation.

## Result

The four texts hold 4,096 scored positions, half code and half prose. Splash was captured twice by [issue #43](https://github.com/ddonofrio/lwie/issues/43): `run-4` decodes the reply as it does when it serves, and `run-1` reads the text again in windows of 256 positions.

| Keys and values | Splash capture | Same top token | Overlap of the odds | Mean KL | Code, same top | Prose, same top |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| f32 | `run-4` | 95.80% | 96.14% | 0.0250 | 97.61% | 93.99% |
| f32 | `run-1` | 96.02% | 96.23% | 0.0230 | 97.85% | 94.19% |
| int8 | `run-4` | 95.63% | 96.18% | 0.0229 | 97.66% | 93.60% |
| int8 | `run-1` | 96.04% | 96.19% | 0.0226 | 97.66% | 94.43% |

- **The reference passes the mark.** The maintainer set it on 24 December 2026 at 98% of Splash's agreement with itself: 94.51% of the first choices or 95.07% of the odds. Splash's two captures agree with each other at 96.4% and 97.0%.
- **A plain 98% is not reached**, on either measure.
- **Prose alone falls below the mark.** Its first choices agree at 93.6% to 94.4% and its odds at 94.3% to 94.4%. The rule counts all positions together, so a comparison on prose only would look like a failure.
- **Neither capture is nearer to the exact calculation.** The figures for both differ by at most 0.4 points.
- **The int8 mode is not nearer to Splash** than f32 over whole texts, although the launch uses int8. This rejects the second half of the prediction in QWEN4-14.

[check.json](check.json) has the figures of each text and mode.

## Does rounding explain the rest?

The rows that the draft reads differ from Splash's by a median of 5% to 7% of their length after block 19, and 10% to 15% after block 35. A wrong formula could hide in that. So the f32 reference was changed by amounts of rounding size and compared with itself, on `g-code` and `g-prose`, with 1,024 positions each.

| Change | Same top token, code / prose | Overlap, code / prose | Block 19, median | Block 35, median |
| --- | ---: | ---: | ---: | ---: |
| int8 keys and values | 97.5% / 95.2% | 98.0% / 95.0% | 2.8% / 3.3% | 8.6% / 10.5% |
| Splash's epsilon, 128 times larger, in the recurrent norm | 98.0% / 95.4% | 98.4% / 95.1% | 2.5% / 3.6% | 7.7% / 10.8% |
| bf16 rounding of each mix and of the streams | 96.9% / 94.9% | 97.8% / 94.9% | 4.4% / 4.3% | 9.8% / 10.9% |
| The three together | 97.0% / 95.8% | 97.6% / 95.1% | 5.2% / 4.7% | 10.2% / 11.4% |
| *For comparison: f32 against Splash `run-1`* | 97.4% / 94.5% | 97.8% / 94.3% | 5.0% / 4.7% | 10.3% / 11.7% |

Changes of rounding size move the model about as far from itself as it is from Splash. Two more signs point the same way:

- The difference starts small and grows along the text. At the first token, Splash and the variants are equally near to the f32 reference, as the next table shows. A large error in a formula would already separate Splash there.
- Over the first 20 tokens the int8 mode is nearer to Splash than f32: 1.1% against 2.2% after block 19 of the prose text, and 2.2% against 4.4% after block 35. This is what an int8 Splash should show before the small differences grow.

The distance to the f32 reference at the start of the text, for `g-code` / `g-prose`:

| Against the f32 reference | First token, block 19 | First token, block 35 | Median of the first 20, block 19 | Median of the first 20, block 35 |
| --- | ---: | ---: | ---: | ---: |
| int8 keys and values | 0.7% / 0.7% | 0.8% / 0.8% | 1.5% / 1.4% | 2.1% / 1.9% |
| Splash's epsilon | 0.3% / 0.3% | 0.1% / 0.1% | 0.5% / 0.5% | 1.5% / 1.6% |
| bf16 rounding | 1.6% / 1.6% | 1.2% / 1.2% | 1.4% / 0.8% | 2.1% / 1.7% |
| The three together | 0.8% / 0.8% | 0.9% / 0.9% | 4.3% / 4.5% | 6.5% / 4.5% |
| *Splash `run-1`* | 0.7% / 0.7% | 0.9% / 0.8% | 2.3% / 2.2% | 3.5% / 4.4% |

[variants.jsonl](variants.jsonl) has every figure of this test.

**Limits.** The model amplifies any small change to about the same distance, so the table shows that rounding is sufficient. It does not separate rounding from an error of the same size. The first tokens and [the comparison with llama.cpp on a tiny model](../../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md), equal to about 1e-5, are the evidence against a larger one. No variant comes clearly nearer to Splash over whole texts, so none reproduces its rounding. The variants ran on two of the four texts. Splash's epsilon has no visible effect on the agreement, so the reference keeps the original model's.

## Speed and memory

The reference is for comparisons, so these figures only help to plan a run. Each comes from one run on the Mac mini with Apple M5 Pro and 24 GiB, with nothing else running.

| Run | Tokens | Time | Tokens per second |
| --- | ---: | ---: | ---: |
| One sequence, `--record compact` | 512 | 22.7 s | 23 |
| The same with `--draft 7` | 512 | 38.7 s | 13 |
| Four sequences, `--record compact --draft 7` | 4,268 | 307.5 s | 14 |
| Three long sessions, `--record compact`, one run each | 8,282 to 8,317 | 274 to 280 s | 30 |
| 80 short sequences, `--record compact` | 25,110 | 975 s | 26 |
| Each text of the check, all records and `--draft 7` | 1,062 to 1,073 | 74 to 79 s | 14 |

The pages of the model count as resident memory: 15 to 20 GB, which the system can take back. The process itself used 0.7 GB in the first run and 1.2 GB in the second.

## Repeat it

The model is `Qwen4-35B-A3B-UD-IQ4_XS`, with the digests of [the Splash baseline](../qwen4-splash-baseline/README.md#identities). The reference was built from commit `e239bad`, whose compute library equals the one of [pull request 64](https://github.com/ddonofrio/lwie/pull/64). Every metadata check of the configuration passed on the real file.

```sh
cargo build --release --locked --example reference --manifest-path modules/apple-m5-pro/qwen4/compute/Cargo.toml
python benchmarks/reference_check.py REFERENCE_EXAMPLE MODEL-00001-of-00002.gguf EVIDENCE OUT
```

`EVIDENCE` holds the texts and the two captures of the fidelity protocol. The script runs one text and one mode at a time and deletes the logits after their scores, so it needs about 1.2 GB at its peak.

For the rounding test, apply [variants.diff](variants.diff), build into `target-variants` and run [variants.py](variants.py), which explains its folders. The change is an experiment and is not in the library.
