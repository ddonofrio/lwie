# Expert routing

Each token uses 8 of the 256 experts of each block. All 10,240 routed experts take 16.25 GiB, and Splash keeps 6,614 of them in memory on this Mac. This note asks how concentrated the uses are, how many experts a store of a given size has to read, and what more memory buys. It belongs to [issue #49](https://github.com/ddonofrio/lwie/issues/49) and the investigation [QWEN4-15](../../../.agents/investigations/qwen4-15.md).

The short answer: experts are used widely, recency decides which to keep, and memory pays. One more GiB takes away 36% of the reads.

## Results

Four sessions of Splash's replies, recorded on 24 December 2026: `code-1`, `prose-1` and `code-2` with 8,192 generated tokens each and `prose-2` with 4,096. Pair A counts `code-2` and `prose-2` after the other two sessions, and pair B counts `code-1` and `prose-1` after the other two.

| Question | Answer |
| --- | --- |
| Are a few experts enough? | No. The median block needs 121 of its 256 experts for 90% of the uses and 197 for 99% |
| Is the used set stable? | Within one kind of text. The best 6,614 experts of one prose session cover 96% of the other's uses, and only 47% to 57% of a coding session's |
| Is Splash's policy at the optimum? | No. It reads about three times what the optimum reads, but the optimum knows the future |
| Is there a better policy? | None beats Splash's in every quarter, which was the rule. *Switching* comes closest: 11% fewer reads in pair A and 6% in pair B, and more in one quarter of each |
| What does 1 GiB buy? | 36% fewer reads under Splash's policy, in both pairs. A second GiB takes away 37% to 38% of the rest |
| Does the next router predict the experts? | Its best 8 name 61% of them. Among the absent ones, about one guess in 13 to 22 is right |
| Does a rejected row cost more experts? | No. It costs the same as an accepted one |

These are counts of reads, not times. [Issue #44](https://github.com/ddonofrio/lwie/issues/44) measures what a read costs.

### Concentration

The fewest experts of a block that hold a share of its uses, as median (lowest to highest block).

| Session | Tokens | 90% | 99% | 99.9% | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-1 | 8,192 | 74 (36 to 135) | 159 (95 to 206) | 209 (153 to 240) | 238 (191 to 255) |
| prose-1 | 8,192 | 59 (37 to 112) | 123 (93 to 176) | 171 (135 to 210) | 201 (161 to 235) |
| code-2 | 8,192 | 104 (63 to 157) | 179 (142 to 215) | 219 (194 to 242) | 243 (226 to 253) |
| prose-2 | 4,096 | 77 (51 to 129) | 145 (111 to 184) | 184 (154 to 216) | 208 (174 to 234) |
| Together | 28,672 | 121 (102 to 168) | 197 (185 to 222) | 232 (223 to 246) | 252 (246 to 256) |

<details><summary>Each block, all sessions together</summary>

| Block | 90% | 99% | 99.9% | All | Block | 90% | 99% | 99.9% | All |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 159 | 219 | 239 | 255 | 20 | 113 | 197 | 232 | 251 |
| 1 | 137 | 213 | 238 | 255 | 21 | 140 | 213 | 239 | 252 |
| 2 | 136 | 212 | 243 | 254 | 22 | 126 | 197 | 229 | 248 |
| 3 | 116 | 198 | 234 | 254 | 23 | 121 | 202 | 236 | 253 |
| 4 | 127 | 202 | 234 | 253 | 24 | 107 | 185 | 229 | 253 |
| 5 | 116 | 201 | 236 | 256 | 25 | 116 | 192 | 232 | 253 |
| 6 | 117 | 196 | 235 | 256 | 26 | 124 | 189 | 223 | 254 |
| 7 | 118 | 199 | 239 | 254 | 27 | 113 | 197 | 235 | 254 |
| 8 | 133 | 206 | 239 | 254 | 28 | 107 | 185 | 225 | 248 |
| 9 | 123 | 193 | 231 | 250 | 29 | 104 | 186 | 226 | 248 |
| 10 | 119 | 195 | 234 | 250 | 30 | 105 | 195 | 232 | 252 |
| 11 | 125 | 194 | 228 | 252 | 31 | 103 | 190 | 226 | 252 |
| 12 | 124 | 187 | 224 | 249 | 32 | 105 | 191 | 229 | 251 |
| 13 | 125 | 195 | 230 | 250 | 33 | 105 | 189 | 230 | 254 |
| 14 | 168 | 222 | 246 | 256 | 34 | 109 | 192 | 231 | 252 |
| 15 | 124 | 205 | 238 | 255 | 35 | 116 | 195 | 229 | 252 |
| 16 | 124 | 207 | 236 | 255 | 36 | 117 | 203 | 236 | 252 |
| 17 | 123 | 197 | 230 | 249 | 37 | 111 | 196 | 229 | 246 |
| 18 | 148 | 208 | 238 | 253 | 38 | 128 | 204 | 231 | 247 |
| 19 | 102 | 190 | 226 | 250 | 39 | 131 | 210 | 240 | 252 |

</details>

### Movement

Share of the uses of each column that fall on the 6,614 most used experts of the row.

| Chosen from | code-1 | prose-1 | code-2 | prose-2 |
| --- | ---: | ---: | ---: | ---: |
| code-1 | 99.25% | 64.15% | 89.76% | 62.80% |
| prose-1 | 48.75% | 99.86% | 57.33% | 96.12% |
| code-2 | 92.18% | 65.67% | 98.36% | 69.37% |
| prose-2 | 47.25% | 96.44% | 54.86% | 99.61% |

The same with the set of the first quarter of each session.

| Session | Quarter 1 | Quarter 2 | Quarter 3 | Quarter 4 |
| --- | ---: | ---: | ---: | ---: |
| code-1 | 99.76% | 98.66% | 98.99% | 97.52% |
| prose-1 | 99.91% | 99.70% | 99.51% | 99.42% |
| code-2 | 98.85% | 96.33% | 93.16% | 92.76% |
| prose-2 | 99.68% | 98.37% | 98.07% | 98.60% |

### Policies

Experts read per generated token, in passes of one token, for each number of slots. The quarters are counted at 6,614 slots.

| Policy | Pair A, 6,614 | 7,244 | 7,874 | Quarters below Splash | Pair B, 6,614 | 7,244 | 7,874 | Quarters below Splash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Optimum | 1.078 | 0.639 | 0.343 | 8 of 8 | 0.534 | 0.311 | 0.159 | 8 of 8 |
| Adaptive, as Splash | 3.301 | 2.124 | 1.324 | 0 of 8 | 1.640 | 1.047 | 0.658 | 0 of 8 |
| Least recently used | 3.118 | 1.965 | 1.193 | 2 of 8 | 1.573 | 0.981 | 0.604 | 1 of 8 |
| Frequency, half-life 128 | 3.090 | 1.980 | 1.216 | 6 of 8 | 1.624 | 1.018 | 0.629 | 7 of 8 |
| Frequency, half-life 256 | 3.407 | 2.059 | 1.239 | 4 of 8 | 1.743 | 1.080 | 0.653 | 5 of 8 |
| Frequency, half-life 1024 | 6.653 | 3.852 | 2.028 | 0 of 8 | 3.115 | 1.811 | 0.972 | 0 of 8 |
| Switching, half-life 256 | 2.947 | 1.875 | 1.145 | 7 of 8 | 1.535 | 0.963 | 0.597 | 7 of 8 |
| Fixed | 40.017 | 29.762 | 19.982 | 0 of 8 | 40.325 | 30.715 | 22.717 | 0 of 8 |

- **Recency holds most of the value.** Counts of uses with a half-life of 1,024 tokens read about twice as much as Splash's policy, and a fixed set more than ten times as much.
- **Splash's policy loses at changes of text.** In the first quarter of `prose-2`, after `code-2`, it reads 4.34 experts per token and least recently used reads 3.16. The likely reason is that its list of repeated experts still holds the text before.
- **Switching** runs least recently used and a count of uses with a half-life of 256 tokens beside the store, on expert numbers only. The store evicts what the one with fewer misses in the last 32 tokens would not keep. At 6,614 slots it reads more than Splash's policy in one quarter of each pair. The clear loss is the first quarter of `prose-1`, 1.57 against 1.42. The other, in `prose-2`, is 1.06 against 1.05.
- **Where it loses.** At the start of a reply. A count of uses still ranks the text before, and for the first 1,000 tokens or more it reads more than recency. In `prose-1` the count was in charge when `code-1` ended, and the loss falls in the first 256 tokens. An engine knows when a request starts. Following recency for its first 256 tokens turns that loss of 11% into 0.3%, and the pairs read 11% and 8% fewer experts than under Splash's policy. The largest loss left in a quarter is 1.5%. On the short texts below, the same rule gives away most of the gain, 0.4% instead of 3.8%. Only clearing both miss counts at each request is better than plain switching in all three sets, by 0.2% to 1.0%, but leaves 9% of loss in `prose-1`. This was tried outside the tool, and [issue #49](https://github.com/ddonofrio/lwie/issues/49) has the figures.
- **It stays a candidate for [issue #54](https://github.com/ddonofrio/lwie/issues/54).** The rule of every quarter decides whether a policy beats Splash's, not what LWIE's store uses.
- **How far to trust it.** Switching was designed after these results were known, so the second pair confirms its half-life and not the idea. After the four long sessions, the four texts of 1,024 tokens of [issue #43](https://github.com/ddonofrio/lwie/issues/43) read 3.8% fewer experts with it, in 10 of 16 quarters. A new pair of sessions would be the clean test.
- **Tried without gain.** Counting the experts that the next router almost chose as part of a use raised the reads in both pairs for every weight (0.03 to 1) and half-life (16 to 256 tokens) tried.

### Width of the pass

Experts read per token · blocks that wait per token, at 6,614 slots. All rows are accepted.

| Policy | Pair | 1 row | 2 rows | 4 rows | 8 rows |
| --- | --- | ---: | ---: | ---: | ---: |
| Optimum | A | 1.078 · 1.022 | 1.079 · 0.989 | 1.079 · 0.938 | 1.078 · 0.859 |
| Optimum | B | 0.534 · 0.508 | 0.534 · 0.496 | 0.534 · 0.480 | 0.534 · 0.452 |
| Adaptive, as Splash | A | 3.301 · 2.901 | 3.303 · 2.684 | 3.312 · 2.380 | 3.338 · 1.977 |
| Adaptive, as Splash | B | 1.640 · 1.487 | 1.642 · 1.411 | 1.648 · 1.303 | 1.654 · 1.144 |
| Switching, half-life 256 | A | 2.947 · 2.647 | 2.945 · 2.480 | 2.935 · 2.223 | 2.930 · 1.874 |
| Switching, half-life 256 | B | 1.535 · 1.406 | 1.535 · 1.341 | 1.535 · 1.245 | 1.535 · 1.105 |

Different experts of a block in one pass. The first row is always accepted, and the last two columns continue the same 80 places with the text or with what DFlash2 proposed and the model rejected.

| Rows | Long sessions | Accepted rows | Rejected rows |
| --- | ---: | ---: | ---: |
| 1 | 8.0 | | |
| 2 | 12.5 | 12.6 | 12.8 |
| 4 | 19.4 | 19.8 | 20.1 |
| 8 | 29.5 | 30.9 | 30.7 |
| 16 | 43.2 | | |

### Prediction

| Predictor | Uses it names |
| --- | ---: |
| Best 8, 12 and 16 of the next block's router, on this block's input | 61.3%, 72.0%, 77.7% |
| Same block, previous token | 44.2% |
| Same block, previous 2, 4 and 8 tokens | 54.0%, 64.0%, 74.1% |
| Same block, previous 16, 32 and 64 tokens | 83.0%, 89.5%, 93.8% |

The store already holds what the recent tokens used, so only the absent experts matter to read-ahead. Splash reads the likeliest absent one of each block. The replay does the same, and also asks for a lead of the guess's score over the ninth of its row.

| Lead at least | Pair A, misses avoided | Wrong reads per token | Pair B, misses avoided | Wrong reads per token |
| ---: | ---: | ---: | ---: | ---: |
| 0 (Splash) | 27.7% | 10.9 | 26.6% | 9.0 |
| 0.25 | 10.0% | 1.5 | 8.6% | 1.2 |
| 0.50 | 3.4% | 0.3 | 2.8% | 0.3 |

Reading up to 8 guesses instead of one avoids 34% and 32%, with 16.7 and 14.0 wrong reads per token.

### Against Splash's own counters

`/status` before and after each of Splash's replies of 12,000 tokens, against the adaptive policy in passes of 3 tokens over the shorter sessions, each after the ones before it.

| Session | Uses resident, Splash | Replay | Experts read per token, Splash | Replay | Right guesses of those read ahead, Splash |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-1 | 98.86% | 98.83% | 3.34 | 2.52 | 7,159 of 92,169 (7.8%) |
| prose-1 | 99.60% | 99.62% | 1.43 | 0.79 | 4,339 of 81,494 (5.3%) |
| code-2 | 98.33% | 98.18% | 4.77 | 3.99 | 10,963 of 92,782 (11.8%) |
| prose-2 | 99.36% | 99.10% | 2.04 | 1.94 | 5,485 of 77,236 (7.1%) |

- The replay reads 5% to 45% less per token than Splash. It has no rejected rows, its wrong guesses evict nothing, and its sessions are shorter. The near equal resident shares hide this difference.
- Splash's right guesses avoid 18% to 25% of its misses, against at most 27% to 28% in the replay.
- **Wrong guesses are 59% to 82% of all the experts that Splash reads while it generates.** That is 7.1 experts or 12.1 MB per token in `code-1`, 6.4 in `prose-1`, 6.8 in `code-2` and 6.0 in `prose-2`. Whether they delay the reads that a block waits for is a question for the Mac.

### Limits

- **The 36% for one GiB is unconfirmed for Splash's real passes.** It holds for accepted rows in passes of 1 to 8 tokens. Real passes also carry rejected rows, and those were recorded at 80 places only, not along whole sessions, so the replay cannot include them.
- Two kinds of text, two sessions each. All four are reasoning without the final answer.
- `prose-2` repeats a pattern from its middle on, which is why only 4,096 of its tokens count.
- The routes come from [the scalar reference](compute/REFERENCE.md) with int8 keys and values, which agrees with Splash on about 96% of first choices, not on all.

## The report

[The example](compute/examples/routing.rs) reads the folders that [the scalar reference records](compute/REFERENCE.md#records) and prints Markdown tables. From the [compute library](compute/README.md) run

```sh
cargo run --release --locked --example routing -- CODE-1 PROSE-1 CODE-2 PROSE-2 --prompts 125,90,120,103 --earlier 2
```

Each line of a folder's `sequences.txt` is one session. `--prompts` gives the prompt tokens of each session. The head of the example lists the other options. This command, which is pair A, takes 70 seconds on four cores.

| Section | What it answers |
| --- | --- |
| Experts that cover the generated uses | How many experts of each block hold 90%, 99% and 99.9% of its uses |
| How much the set moves | How well the most used experts of one session, or of its first quarter, serve the others |
| What predicts the experts of a token | How many of its experts the next block's router names from this block's input, and how many the tokens before used |
| Different experts of a block in one pass | What a pass of 2, 4, 8 or 16 rows costs in experts, on accepted and on rejected rows |
| Experts read | Misses per token for each policy, store size and pass width |
| Reading ahead for the next block | Misses that reading 1, 2, 4 or 8 predicted experts ahead avoids, and the wrong reads it costs. A second table asks for a lead of the first guess |

## Input

| File | Shape | Needed for |
| --- | --- | --- |
| `sequences.txt` | One line of token IDs for each session | Everything |
| `experts.u16` | tokens × 40 × 8, best first | Everything |
| `next-experts.u16`, `next-scores.f32` | tokens × 39 × 16, best first, the raw scores of the router of block b + 1 on the input of block b's experts | Prediction and read-ahead |

The tool checks the size of each file, and that no row repeats an expert.

`--branches` takes a folder of the same kind whose sequences follow a session for a while and then continue with tokens that a draft proposed and the model rejected. The tool finds where each one leaves its session.

## What the replay assumes

- A pass goes through the 40 blocks in order. All the experts that its rows use in a block must be in slots together.
- The prompt is read in passes of 2,048 tokens, as Splash does, and the reply in passes of `--rows` tokens. Every proposed token counts as accepted, so real passes, which also carry rejected rows, read more.
- The store keeps its content between sessions. The `--earlier` sessions fill it and are not counted.
- A miss is one expert read of 1,703,936 bytes. A block waits once however many experts it misses, so the report counts the waiting blocks too.
- Read-ahead is an upper bound: it counts every right guess as if it arrived in time, and a wrong one takes no slot and evicts nothing.
- One store serves all 10,240 experts. Splash has one recycler for each expert size, and every routed expert of this file has the same size.
- Splash visits the experts of a block in the order of its tiles, and the replay in the order of their numbers. This can change which of two equally old experts leaves.

## Policies

| Policy | Rule |
| --- | --- |
| Optimum | Evicts the expert whose next use is furthest away. If that use is not counted, or never comes, the expert goes first, because reading it again costs nothing here. It knows the future, and no policy has fewer counted misses in total |
| Adaptive, as Splash | [Splash's recycler](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/SlotRecycler.hpp), adaptive replacement with protection from long prompts |
| Least recently used | Evicts the expert used longest ago |
| Frequency | Evicts the expert with the fewest uses, where a use loses half its value every so many tokens. It remembers experts that are not in memory. A lasting preference for some experts would favor it |
| Switching | Evicts what least recently used or *Frequency* would not keep, whichever missed less in the last 32 tokens. It keeps the expert numbers of both, but only one store |
| Fixed | The experts most used in the earlier sessions stay for good |

The optimum is a limit for counted misses only. Another policy may have fewer waiting blocks, and the reads of prompts are free to the optimum. The column of other reads shows a policy that saves misses in the reply by reading more in the prompt.

## How to read the result

All policies replay the same routes, so the comparison is paired. A policy beats Splash's when it has fewer misses in every quarter of every counted session, which its column counts. A half-life is chosen on one pair of sessions and confirmed on the other. The value of 1 GiB is the difference between 6,614 and 7,244 slots under the same policy.

Splash's own counters check the replay. `/status` gives the experts routed and read for each measured request. The adaptive policy at 6,614 slots should land near them, a little below for lack of rejected rows.

## The recorded routes

1. **Sessions.** Splash's replies to two coding and two prose prompts, 12,000 tokens each at temperature 0, with `/status` before and after, from the thread of [issue #42](https://github.com/ddonofrio/lwie/issues/42).
2. **Routes.** The scalar reference over the first tokens of each session, from [issue #48](https://github.com/ddonofrio/lwie/issues/48).
3. **Rejected rows.** 80 sequences that leave the four texts of [issue #43](https://github.com/ddonofrio/lwie/issues/43) with proposals of DFlash2, from [issue #50](https://github.com/ddonofrio/lwie/issues/50).

The routes take 1.1 GB and are not in the repository. The reference makes them again from the token IDs.
