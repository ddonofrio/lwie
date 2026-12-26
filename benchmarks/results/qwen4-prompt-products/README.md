# Dense products of a Qwen4 prompt

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 25 December 2026 for [issue #169](https://github.com/ddonofrio/lwie/issues/169), on the Mac mini with M5 Pro and 24 GiB, at commit `dc53fe68`. [QWEN4-74](../../../.agents/investigations/qwen4-74.md) holds the investigation and names the forms.

**The products of a prompt with the dense matrices run at the speed of Splash's kernels, and whole prompts take 10% less time.** The form before took about 40% longer than Splash's.

## Whole prompts

Milliseconds of the prompt, over the text of [the first report](../qwen4-prompt/README.md), with one form for all matrices.

| Tokens | Visits | Before, `staged-48-2-subnormal` | New, `staged-48-2-batch-32-gather-subnormal` | Change |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 2 | 1,856 | 1,658 | -10.7% |
| 32,000 | 1 | 15,781 | 14,240 | -9.8% |

- Two equal arms differ by 0.7 ms on average at 4,000 tokens. The first tokens agree.
- **Peak footprint 19.0 GB**, under the ceiling of 20.03. Swap stayed flat, without a thermal warning.
- **Splash takes 12,560 ms to its first token at 32,000 tokens**, measured in another session and through its server.

**The default, `Selection::ByMatrix`**, ran later at `cffdf352`: 1,700 ms against 1,894 for `staged-48-2-subnormal` at 4,000 tokens, two visits, 10.2% less. Both arms were about 40 ms slower than above, so compare only within a session.

At `dba6e365` the default and one form for all matrices were level: 1,703 and 1,698 ms to the first token at 4,000 tokens, four visits, and 14,385 and 14,392 at 32,000, two visits.

**The products keep every bit.** The default, `staged-48-2-subnormal` and `sets-4` write the same rows and scores, byte for byte, over the texts of the fidelity gate.

**Fidelity passes** by the prompt route with that default, over texts of about 1,000 tokens: 95.34% of first choices (mark 94.51%) and 96.12% of odds (mark 95.07%), as with the form before.

Other forms at 4,000 tokens, two visits, at `dc53fe68`:

| Form | ms | Against `staged-48-2-subnormal` |
| --- | ---: | ---: |
| `staged-48-2-step-64-subnormal` | 1,793 | -63 |
| `held-3-1-inputs-64-subnormal` | 1,780 | -76 |
| `held-2-1-subnormal` | 1,743 | -113 |
| `held-2-1-once-subnormal` | 1,714 | -143 |

## Products alone

GPU milliseconds for eight matrices and 2,048 rows, one after another, medians of four rounds in mirrored orders. In brackets, 1e12 products of a weight and a value a second. `sets-4` is the first kernel. Each row names the best form.

| Matrices | `sets-4` | Best form | Splash |
| --- | ---: | ---: | ---: |
| Q5_K 2,048 to 12,288 | 55.10 (7.5) | 34.22 (12.1), staged | 33.72 (12.2) |
| Q8_0 4,096 to 2,048 | 18.00 (7.6) | 11.90 (11.6), staged | 11.67 (11.8) |
| Q8_0 2,048 to 8,192 | 35.67 (7.7) | 25.18 (10.9), staged | 23.70 (11.6) |
| Q8_0 2,048 to 512 | 2.29 (7.5) | 1.51 (11.4), staged | 1.52 (11.3) |
| Q8_0 512 to 2,048 | 2.42 (7.1) | 1.51 (11.4), staged | 1.44 (12.0) |
| Q6_K 256 to 8,192 | 5.50 (6.3) | 3.21 (10.7), staged | 3.20 (10.7) |
| Q8_0 8,192 to 260 | 5.10 (6.8) | 3.68 (9.5), staged | 3.39 (10.2) |
| Q8_0 256 to 8,192 | 0.66 (6.6) | 0.37 (11.7), staged | 0.36 (12.1) |
| Q8_0 8,192 to 256 | 0.63 (6.8) | 0.38 (11.4), held | 0.41 (10.4) |
| Q8_0 2,048 to 64 | 0.87 (2.5) | 0.28 (7.6), held | 0.32 (6.7) |
| BF16 2,048 to 512 | 2.28 (7.5) | 1.45 (11.8), held | none |
| BF16 2,048 to 128 | 0.92 (4.7) | 0.36 (12.1), held | none |
| **Quantized products of nine blocks** | 111.45 (7.3) | **72.56** (11.1), each its best | 72.79 (11.1) |

"Staged" is `staged-48` in batches of 32 with gathered outputs, with 1, 2 or 4 SIMD groups, which differ by less than the runs. "Held" is `held-2`.

What each change takes off the products of nine blocks, BF16 matrices included:

| Form | ms |
| --- | ---: |
| `sets-4` | 112.3 |
| `staged-48-2-subnormal`, the one before | 104.2 |
| The same in batches of 32 inputs | 89.3 |
| The same with gathered outputs | 82.8 |
| **Both** | 75.8 |
| Both, with one SIMD group | 75.1 |
| `held-2-1-subnormal` | 88.8 |
| `held-2-1-once-subnormal` | 85.0 |
| Each matrix with its best form | 74.3 |
| Both, with one decode for all inputs, wrong results | 68.5 |

- **Outputs in BF16, as Splash stores them**, take 73.8 in place of 75.8 ms or less, so the present FP32 outputs cost at most 3% of the products.
- `chunk.tsv` has every form over the nine blocks.

## Router

The same idea as in "held", for the scores of the experts. `router_two` writes the weights into the operands once for two sets of 16 rows. `router_staged` keeps them in threadgroup memory for 48 rows of a buffer. First token in milliseconds at `d35da97d`, with the staged mixes, medians. The differences are medians of the pairs of a visit.

| Tokens | Visits | Weights written for each set | `router_two` | `router_staged` |
| ---: | ---: | ---: | ---: | ---: |
| 65 | 3 | 246 (+22) | 227 | **223** (-5) |
| 129 | 3 | 303 (+17) | 284 | **275** (-10) |
| 257 | 3 | 359 (+22) | 338 | **333** (-5) |
| 513 | 3 | 312 (-1) | 313 | 315 (0) |
| 1,025 | 3 | 441 (+15) | **424** | 437 (+12) |
| 4,000 | 4 | 1,656 (+49) | **1,622** | 1,652 (+53) |
| 32,000 | 2 | 14,050 (+169) | **13,881** | 14,281 (+400) |

- **`router_two` gains in every visit** at every length but 513 tokens, where it is level. Two equal arms differ by up to 2 ms. The first visit at 32,000 became faster from run to run, so the size of that gain is uncertain.
- **The stage of the router takes 55 ms at 4,000 tokens**, before 98. `router_staged` takes 86.
- **Fidelity passes** with 95.46% of first choices and 96.28% of odds. None of 4,992 rows has other experts than sums in f64, with any of the three. The unit test gives all of them a mean error of 9.3e-9 of the sum of sizes and a largest one of 1.9e-7.
- **Without the form, one first token differs**, at 129 tokens. Rounding decides between two close choices there.
- **Threadgroups of 32 experts, not 256, gained nothing**, so that form left the code. Commit `3894a133` has it.
- Peak footprint 19.0 GB, swap flat.

### Four SIMD groups that share the weights

`router_shared` against `router_two`, the default before, on the Mac mini at `0cdc4cdc`, 2026-12-26, under [the rule for timings](../../steady.md): the fan at its maximum, and every run accepted. All visits come from one process for the lengths up to 769 tokens and one for 1,025 and 4,000, with the arms in mirrored order. The rule asks for four processes of each arm, so the pairs carry the sign of a difference here, and a comparison over processes has to confirm its size. That tree holds the forms of [issue #211](https://github.com/ddonofrio/lwie/issues/211) too, off in these arms. The differences are `router_shared` minus `router_two`, visit by visit. [router-shared.tsv](router-shared.tsv) has every visit.

| Tokens | Visits | First token, `router_two` | First token, median | Mean, 95% interval | Range | Faster visits | GPU time, median | Faster visits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 12 | 209.8 ms | -10.7 ms | -11.6 (-15.8 to -7.4) | -27.9 to -1.9 | 12 | -10.5 ms | 12 |
| 129 | 12 | 246.2 ms | -10.0 ms | -9.9 (-14.1 to -5.7) | -20.7 to +0.6 | 11 | -10.4 ms | 12 |
| 257 | 12 | 309.6 ms | -6.9 ms | -7.0 (-11.3 to -2.7) | -14.3 to +10.7 | 11 | -7.9 ms | 11 |
| 449 | 12 | 388.1 ms | -7.4 ms | -7.1 (-10.7 to -3.4) | -15.6 to +3.6 | 10 | -4.6 ms | 11 |
| 513 | 12 | 317.8 ms | +0.2 ms | +0.2 (-0.3 to +0.7) | -1.1 to +1.6 | 5 | -6.0 ms | 10 |
| 769 | 12 | 335.6 ms | -6.7 ms | -6.9 (-7.4 to -6.4) | -8.3 to -6.0 | 12 | -8.6 ms | 12 |
| 1,025 | 8 | 417.6 ms | -1.4 ms | -1.8 (-3.7 to +0.1) | -5.2 to +1.1 | 7 | -1.8 ms | 8 |
| 4,000 | 8 | 1,481.3 ms | -3.2 ms | -5.8 (-11.8 to +0.3) | -23.2 to -0.9 | 8 | -4.5 ms | 8 |

- **It saves 2% to 5% of a prompt of 65 to 449 tokens and of 769.** At 1,025 and 4,000 tokens the first token is level: the intervals hold zero, although the GPU works 1.8 and 4.3 ms less in the mean. At 513 tokens the first token is level, although the GPU works 6 ms less. The cause is not known.
- **`router_staged` lies between the two.** It is slower than `router_shared` in the median at every length but 513, where the three are level: by 6.2 ms at 65 tokens, 9.1 at 129, 1.8 at 257, 1.2 at 449 and 3.7 at 769. The intervals at 257 and 449 tokens hold zero. So no length needs it.
- **The unit test on the M5 Pro** gives `router_shared` a mean error of 9.27e-9 of the sum of sizes against sums in f64 and a largest one of 1.93e-7. `router_two` has 9.26e-9 and 1.93e-7, and its limit is 9.5e-7. In 4,992 rows of a prompt of 4,000 tokens no row has other experts than sums in f64.
- **The first and the next token and their margin** are the same with the three forms at every length.
- **The scores of the fidelity gate have the same bits** with both forms at `98af632b`: the logits, hidden rows and captured blocks of its texts of 1,062 to 1,073 tokens. That was seen on these texts and is no promise for others. The gate passes with 95.43% of first choices and 95.94% of odds. The marks are 94.51% and 95.07%.
- An earlier run at `98af632b` gave -2.1 ms at 1,025 tokens and -10.3 at 4,000. Its fan was automatic, so this table replaces it.
- Swap went from 742 to 728 MB.
