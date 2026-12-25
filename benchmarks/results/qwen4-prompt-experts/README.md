# Routed experts of a Qwen4 prompt

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 25 December 2026 for [issue #170](https://github.com/ddonofrio/lwie/issues/170), on the Mac mini with M5 Pro and 24 GiB. [QWEN4-79](../../../.agents/investigations/qwen4-79.md) holds the investigation and names the forms.

**The two products of the experts take half their time, and a prompt gives its first token 12% earlier.** They are 5% slower than Splash's, where the first form was twice as slow.

## Whole prompts

First token in milliseconds, two visits in mirrored order, commit `54fda189`. The text is the one of [the first report](../qwen4-prompt/README.md).

| Tokens | Before | New form | Change |
| ---: | ---: | ---: | ---: |
| 4,000 | 2,715 and 2,727 | 2,349 and 2,414 | -12.5% |
| 32,000 | 23,327 and 23,287 | 20,544 and 20,281 | -12.4% |

- **Without the rounding of the outputs to BF16** it takes 2,378 and 2,421 ms at 4,000 tokens, so most of the gain keeps FP32 outputs.
- **Over the rows of a whole group**, and not of one chunk, it saves 27 ms more on average at 4,000 tokens. The two visits differ by more than that, but each pair has the same sign, and so did an earlier form: 27 ms at 4,000 tokens and 235 at 32,000. It takes 150 MB more of working memory at 32,000.
- **With every new form of the pass**, one visit at 32,000 tokens takes 18,276 ms over whole groups and 18,795 over single chunks. The fidelity gate by the prompt route passes: 95.90% of first choices against a mark of 94.51%, and 96.24% of odds against 95.07%.
- **Peak footprint 19.0 GB**, under the ceiling of 20.03. Swap stayed flat, without a thermal warning.

Device time of the stages at 4,000 tokens, one visit each. Those before come from the first report.

| Stage | Before | New form |
| --- | ---: | ---: |
| Gate and up | 529 | 273 |
| Down | 247 | 124 |
| Sum | 26 | 16 |

## Kernels alone

Two blocks, four chunks of 2,048 rows and recorded routes, every expert in the store. Milliseconds of the device for a block and a chunk, six rounds, as medians. The rate counts products of a weight and a value in both products together.

| Form | Gate and up | Down | Both | Million million a second |
| --- | ---: | ---: | ---: | ---: |
| Before, `copied` | 6.25 | 3.08 | 9.33 | 5.5 |
| Rows in place, `pair` | 4.80 | 1.95 | 6.75 | 7.6 |
| Scales decoded once, `pair-once` | 4.08 | 1.94 | 6.02 | 8.6 |
| **Weights held, `pair-hold32-step32-once-bf16`** | 3.26 | 1.56 | 4.82 | 10.7 |
| Splash's kernels | 3.06 | 1.53 | 4.59 | 11.2 |
| One decode for all rows, wrong results | | | 3.94 | 13.1 |
| Rows of 8 bits, the best of three forms, [rejected](../../../.agents/investigations/qwen4-80.md) | 3.31 | 2.45 | 5.76 | 8.9 |

- **Splash's row leaves out its sort and its sum**, which run in other kernels. Ours take 1.32 and 0.36 ms beside the products, and [a newer sort](../../../.agents/investigations/qwen4-77.md) replaces that one.
- **Tiles of 32 rows win.** With held weights, tiles of 16 rows take 6.20 ms for both products and tiles of 64 take 5.85, against 4.85 in the same run.
- With half of the experts in rooms, as a prompt reads them, the new form takes 5.10 ms and the first one 10.07.

[kernels.tsv](kernels.tsv) has every form.
