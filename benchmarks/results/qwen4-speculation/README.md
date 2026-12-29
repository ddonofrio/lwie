# Qwen4-35B-A3B with speculation: LWIE beside Splash

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again) Nothing held the clock of the GPU in these runs, so [issue #95](https://github.com/ddonofrio/lwie/issues/95) has to repeat the comparison before its lead counts. Fidelity, repeated seeds and memory need no clock.

Measured on 25 December 2026 for [issue #90](https://github.com/ddonofrio/lwie/issues/90), on the Mac mini with M5 Pro and 24 GiB. [The speculation loop](../../../modules/apple-m5-pro/qwen4/speculation.md) checks several guesses of the draft in one pass. [QWEN4-42](../../../.agents/investigations/qwen4-42.md) holds the investigation and the plan fixed before the first run.

**The engine is commit `beedbd15`, a tree that joins every open piece of the engine.** It is not main and not the branch of this report. The pieces reach main one by one, and [issue #95](https://github.com/ddonofrio/lwie/issues/95) measures the result.

## Speed

**LWIE generates 33% to 50% faster than Splash on the four texts of [the baseline](../qwen4-splash-baseline/README.md).** Both sample with Splash's launch settings (temperature 1.0, top_p 0.95, top_k 20) and write 1,024 tokens. Six processes alternated: Splash, LWIE, LWIE, Splash, Splash, LWIE. Each gave four replies for each text. Tokens per second, median and range of 12 replies:

| Text | Splash | LWIE | Ratio of the medians, 95% interval |
| --- | ---: | ---: | ---: |
| `code` | 108.8 (102.2 to 116.9) | **160.6** (149.5 to 172.3) | 1.48 (1.42 to 1.54) |
| `code-new` | 114.8 (101.1 to 154.5) | **172.5** (163.5 to 226.3) | 1.50 (1.41 to 1.68) |
| `prose` | 99.9 (97.8 to 104.4) | **132.7** (128.4 to 133.5) | 1.33 (1.30 to 1.35) |
| `prose-new` | 105.1 (101.4 to 111.4) | **144.5** (135.0 to 151.8) | 1.37 (1.31 to 1.43) |

The interval comes from drawing the 12 replies of each engine again, and it leaves out what differs between processes. Medians of single processes:

| Text | Splash 1, 2, 3 | LWIE 1, 2, 3 |
| --- | ---: | ---: |
| `code` | 107.6, 109.5, 108.1 | 164.3, 156.8, 160.6 |
| `code-new` | 113.6, 119.4, 113.6 | 182.7, 171.5, 167.9 |
| `prose` | 98.1, 101.8, 100.6 | 130.3, 132.0, 133.4 |
| `prose-new` | 105.1, 104.9, 106.2 | 144.3, 145.1, 141.8 |

[visits.tsv](visits.tsv) has every reply. A few replies to `code-new` are far faster than the rest in both engines.

What differs between the two sides beside the engine:

- **The client.** Splash answered over HTTP to [its client](../../tools/splash.py), which also samples its memory. LWIE ran inside [`speculate`](../../../modules/apple-m5-pro/qwen4/compute/examples/speculate/main.rs). Both rates are 1,023 tokens over the time after the first one. Issue #95 uses one client.
- **The draft.** Splash loads its own, and LWIE the one that [won the replay](../../../modules/apple-m5-pro/qwen4/prediction-block.md).
- **The order of the replies.** Splash had one uncounted warm-up and changed the text after each reply. LWIE wrote its four replies to a text in a row, without a warm-up.
- **The expert store.** Splash planned 6,614 slots in every start and LWIE 9,331. The next section gives LWIE fewer.

### A cycle

Medians of the 12 replies of LWIE, beside the cycles of Splash in [the baseline](../qwen4-splash-baseline/README.md#what-a-cycle-is), which come from another session.

| Text | LWIE, ms | Tokens | Rows | Splash, ms | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `code` | 18.71 | 3.03 | 5.45 | 22.36 | 2.49 |
| `code-new` | 19.06 | 3.21 | 5.47 | 24.50 | 2.76 |
| `prose` | 17.85 | 2.37 | 5.28 | 20.41 | 2.08 |
| `prose-new` | 17.83 | 2.58 | 5.25 | 21.18 | 2.21 |

The median time of a cycle by its rows, over 17,659 cycles, with the experts that they read:

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 13.67 | 15.12 | 16.22 | 17.04 | 18.00 | 18.68 | 19.45 | 20.64 | 28.50 |
| Cycles | 523 | 1,502 | 2,135 | 3,003 | 1,343 | 1,495 | 3,862 | 3,730 | 23 |

The branch of this report starts from these times. The measured tree started from the times of passes alone, and by a replay the difference is 0.6% when sampling (0.4% to 0.7%, modeled).

### Memory

| | Splash | LWIE |
| --- | ---: | ---: |
| Highest footprint of the process | 18.14 GB | 19.20 GB |

The limit is 20.03 GB. Swap stood at 1,189 MB before the six processes and at 1,173 after them. There was no thermal warning.

## Fidelity

**The passes that gave these rates also pass the fidelity gate.** [The protocol](../../qwen4-fidelity.md) scores 4,096 positions of four texts. The passes of the 48 LWIE replies, with their sizes and trees, ran over those texts. 55% of the positions were in passes of seven or eight rows.

| Compared with Splash, `run-4` | Same top token | Overlap of the odds |
| --- | ---: | ---: |
| **LWIE, all positions** | **96.09%** | **96.26%** |
| *The mark, 98% of Splash's agreement with itself* | 94.51% | 95.07% |
| Splash with itself | 96.44% | 97.01% |
| LWIE, code | 97.80% | 98.14% |
| Splash with itself, code | 98.29% | 98.58% |
| **LWIE, prose** | 94.38% | 94.38% |
| Splash with itself, prose | 94.58% | 95.44% |

**Prose alone is just below the mark**, which is set for all positions together. Splash agrees with itself on prose in 94.58% of the first choices, 0.2 points more than LWIE does with it, and in 95.44% of the odds, 1.1 points more.

## Temperature 0 and plain steps

At temperature 0 a reply should be the text that plain steps give, but for rounding. The control says what rounding does by itself: plain steps that sum the recurrent state in another order. Of 1,023 tokens for each text, with the dense products in registers:

| Text | Tokens that differ from plain steps | In the control | Largest gap | In the control |
| --- | ---: | ---: | ---: | ---: |
| `code` | 19 | 18 | 0.92 | 1.41 |
| `code-new` | 21 | 26 | 0.73 | 1.70 |
| `prose` | 50 | 53 | 2.82 | 2.33 |
| `prose-new` | 36 | 48 | 2.76 | 3.69 |
| All | **126** | **145** | | |

A gap is how far the score of the reply's token lies below the best one of the plain step. The replies differ no more often than the control, and by gaps of the same size.

**A seed repeats its reply.** Two processes gave the same 1,024 tokens for each of the four texts.

## Which choices win

One process each, four replies for each text and arm, tokens per second. The spread between replies is 5% to 10% and more on `code-new`, so differences of a few percent are not resolved.

| Children of a row, share of the draft's odds | `code` | `code-new` | `prose` | `prose-new` |
| --- | ---: | ---: | ---: | ---: |
| **Up to four, all** (the default) | 154.8 | 179.1 | 132.6 | 146.3 |
| Up to two, all | 160.7 | 174.4 | 129.5 | 145.9 |
| One, all | 151.5 | 165.9 | 126.3 | 135.4 |
| Up to four, 0.95 | 153.2 | 161.4 | 131.3 | 143.6 |
| Up to four, 0.9 | 152.6 | 169.1 | 127.0 | 142.5 |

- **A second child pays, and a third and fourth neither gain nor lose.** One child is the slowest or close to it on every text.
- **A cut of the draft's odds gains nothing.** Both cuts are below the default on every text.

| Expert slots | `code` | `code-new` | `prose` | `prose-new` | Experts read a cycle | Footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9,331, the plan (12 replies) | 160.6 | 172.5 | 132.7 | 144.5 | 0.3 to 0.8 | 19.20 GB |
| 8,788 | 157.3 | 177.7 | 128.5 | 142.0 | 0.7 to 2.7 | 18.27 GB |
| 6,614, as Splash | 132.3 | 128.7 | 123.1 | 131.6 | 3.9 to 25.5 | 14.56 GB |

- **With Splash's number of slots, LWIE is still 12% to 25% faster than Splash's medians above.** These replies did not alternate with Splash's.
- **The other slots give the rest of the lead.** The last 543 of them change nothing that these runs can tell.

| Smaller choices | `code` | `code-new` | `prose` | `prose-new` |
| --- | ---: | ---: | ---: | ---: |
| The default | 159.6 | 186.1 | 133.3 | 141.0 |
| The first rate for the whole reply, as with a seed | 161.1 | 181.9 | 134.4 | 149.4 |
| The draft's own odds, not made flatter | 159.2 | 172.7 | 132.2 | 143.3 |
| The draft reads Splash's ranges, not a short list | 164.7 | 175.4 | 130.6 | 144.6 |

**None of the three is resolved.** Their gains were modeled at 0.4% to 1.7%, and the replies vary by more. The defaults stay as modeled. A seed costs no speed that shows.

## A price by the length of the text

**No gain shows from dearer rows in longer texts, so the loop keeps one table of prices** ([issue #189](https://github.com/ddonofrio/lwie/issues/189)). Measured on 26 December 2026 on the [steady testbed](../../steady.md), with the fan at its maximum in High Power. All six processes were accepted, at a mean GPU clock of 1,620 MHz. The engine is the joined tree `283ae761` with both forms of the loop.

A further row costs more in a long text, because it also chooses its blocks. Passes of 1, 2, 4 and 8 rows with every expert in memory, medians of 64:

| Tokens | 1 row, ms | 2 | 4 | 8 | A further row | More than at 1,000 tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 11.52 | 13.18 | 15.63 | 19.57 | 1.12 | |
| 8,000 | 11.99 | 13.83 | 16.73 | 21.32 | 1.31 | 0.21 |
| 32,000 | 12.16 | 14.15 | 17.45 | 22.12 | 1.40 | 0.32 |
| 97,000 | 12.50 | 14.79 | 17.94 | 23.19 | 1.49 | 0.36 |

A further row is the slope of a line through the four sizes. The last column takes the mean of two neighbouring lengths, such as 8,000 and 9,000 tokens. The first reading of the same tokens, with its missing experts, takes 13.76, 16.23, 20.01 and 28.20 ms at 97,000 tokens. It misses 1.70, 3.66, 6.95 and 15.78 experts.

The new form of the loop adds the last column to its prices, and lets its learned factor rise to 3. It ran in turns with the default, with launch sampling, replies of 512 tokens and three texts. Four processes mirrored their order, and the first reply of each form to a text does not count. Speed of the new form over the default, with 95% intervals:

| Tokens | Replies, form and text | `code-rust` | `code-1` | `prose-1` | All three |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,000 | 12 | 0.986 (0.873 to 1.114) | 1.029 (0.992 to 1.067) | 0.986 (0.965 to 1.007) | 1.000 (0.958 to 1.044) |
| 32,000 | 16 | 0.946 (0.855 to 1.047) | 0.995 (0.950 to 1.043) | 1.006 (0.978 to 1.036) | 0.982 (0.945 to 1.021) |
| 97,000 | 24 | 0.990 (0.891 to 1.101) | 0.982 (0.955 to 1.008) | 1.002 (0.982 to 1.022) | **0.991 (0.955 to 1.028)** |
| 1,000, with 6,614 slots | 7 | 0.948 (0.828 to 1.086) | 1.028 (0.971 to 1.089) | 1.041 (1.007 to 1.077) | 1.005 (0.956 to 1.057) |

The line of 1,000 tokens comes from one process, with a smaller expert store.

- **The rule fixed before the run** asked for an interval above 1 at 97,000 tokens and for no loss elsewhere. The first part fails, so the result is not resolved and the default stays.
- **The run is less sharp than planned.** Its standard error at 97,000 tokens is 1.9%, and the plan expected 0.8%. The replies to `code-rust` vary most.
- **The replay of issue #121 had modeled 2.7% more speed** at 97,000 tokens, with replies to short prompts and prices estimated before this run.

The highest footprint was 19.23 GB, and swap went from 720 to 766 MB. [`long_context --rows 1,2,4,8`](../../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-a-long-context) gives the first table. The [form that showed no gain](https://github.com/ddonofrio/lwie/commit/eb16ae101) and its tests stay in the history of pull request 216, and the raw lines are in `~/lwie-row-price-results` on the Mac mini.

## Reproduce it

[How to run the program](../../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#generate-with-the-speculation-loop). The arm of the comparison was `1x4+3`, which also copies guesses from a repeated piece of the text ([issue #122](https://github.com/ddonofrio/lwie/issues/122)). On these texts the arm without copies is level with it. The raw lines with every pass are in `~/lwie-comparison` on the Mac mini.
