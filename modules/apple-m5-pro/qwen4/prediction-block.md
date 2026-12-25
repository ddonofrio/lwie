# The prediction block against DFlash2

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Investigation [QWEN4-16](../../../.agents/investigations/qwen4-16.md) · [How the guesses are counted](../../../benchmarks/qwen4-drafts.md)

Qwen4-35B-A3B carries its own prediction block, `blk.40`. The maintainer's Splash launch uses another draft, RadixArk's DFlash2. [Issue #50](https://github.com/ddonofrio/lwie/issues/50) asks which one gives more tokens per pass and at what cost. A third one is incoai's fine-tune of that DFlash2. **incoai's draft gives the most tokens per pass.** The block guesses the first token better and the later ones much worse. The [guesses kept](#guesses-kept) are measured. The [effect on speed](#what-it-means-in-time) is an estimate. [The block beside DFlash2](#the-block-beside-dflash2) stays open.

The costs of a guess are computed from tensor sizes and from reading code, not timed. MB is 10⁶ bytes. Splash is read at `4250b8664936b2cfb21d556bea517c9dfe1961a8`.

## How each one works

| | Prediction block | DFlash2 |
| --- | --- | --- |
| Network | One block like the trunk's: attention, 256 experts with 8 per token | Five dense layers of width 2,048, each with attention, two short convolutions and a feed-forward part of 6,144 |
| Reads from the target | The four streams after the last block | Rows of blocks 19, 23, 27, 31 and 35, as the next block's mixer reads them |
| Guesses | One per run. Each needs the one before | Seven in one run |
| Link between guesses | Its own hidden row and the guessed token | A table of rank 256 scores each candidate after the one before it |
| Candidates | Any token of the vocabulary | 16 per position |
| Output head | The target's, once per guess | The target's, seven rows in one run |

DFlash2 runs all its rows together, so its weights are read once for seven guesses. A chain of the prediction block reads its weights and the head again for each guess.

## Weights read

| Work | Prediction block, each guess | DFlash2, seven guesses |
| --- | ---: | ---: |
| Dense weights | 40.2 MB | 139.1 MB |
| Experts | 8 of 2.16 MB, 17.3 MB | None |
| Head, whole vocabulary (248,320 rows) | 417.2 MB | 417.2 MB |
| Head, first 95,744 rows and last 320 | 161.4 MB | 161.4 MB |
| Head, 16,384 rows | 27.5 MB | 27.5 MB |

Splash guesses from the 96,064 rows of the fourth line while the last 64 tokens lie in them, else from 148,608 and then from all ([`DFlashDraft.hpp`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/DFlashDraft.hpp), `proposesFrom`). LWIE's Qwen3.5 module uses 16,384 rows plus the tokens of the context.

After each pass both drafts also read the target's rows of the tokens it emitted. DFlash2 takes 14.7 MB of weights for that. The prediction block runs once more over those tokens without the head: 40.2 MB and up to 17.3 MB of experts for each.

For seven guesses and one pass over the emitted tokens:

| Head rows | Prediction block, at least | DFlash2 | Ratio |
| --- | ---: | ---: | ---: |
| 248,320 | 3,380 MB | 571 MB | 5.9 |
| 96,064 | 1,590 MB | 315 MB | 5.0 |
| 16,384 | 653 MB | 181 MB | 3.6 |

A pass of the target over one row reads 1,696 MB of dense weights, 545 MB of experts and 417 MB of head, 2,659 MB in all before rounding the parts. Each further checked row can route up to 545 MB of other experts. [Issue #49](https://github.com/ddonofrio/lwie/issues/49) measures how many they share.

**What follows.** The head is most of the bytes of a guess. With the 96,064 rows, seven chained guesses read 60% of what a pass of the target reads, and DFlash2's read 12%. Three things lower the block's side:

- Fewer guesses per pass. Three guesses with the 96,064 rows read at least 714 MB.
- Fewer head rows, or a bound that skips rows ([issue #51](https://github.com/ddonofrio/lwie/issues/51)).
- Second candidates at a level. They add a row to the target's pass and no work to the block.

Bytes read are not time. They ignore arithmetic, waiting between steps and what the caches hold. [Issue #44](https://github.com/ddonofrio/lwie/issues/44) times Splash's side.

## Memory

| | As stored | In use |
| --- | ---: | ---: |
| Prediction block | 593.9 MB (566 MiB) | The same, or less if its experts share the trunk's store. 553.6 MB of it are experts |
| DFlash2 | 790.3 MB in BF16 | 405.2 MB in 4 bits, of which 254.3 MB are the two tables that link guesses |

The DFlash2 figures follow from its configuration. Splash reports 406.2 MB, and the file has 790 MB, so the reading of its layers fits both.

Kept whole, the block takes 189 MB more. That is about 110 of the trunk's routed experts.

## A second DFlash2 draft

Splash 1.9.1 no longer names RadixArk's draft for this model. Since 1.8.0 its default is `incoai/Qwen4-35B-A3B-DFlash2`, a fine-tune of it with the same layout ([`families.py`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/install/families.py)). The launch keeps RadixArk's. Splash measured it on 49 prompts with another file of the model, UD-Q4_K_M: 4.0% more tokens per pass at temperature 0 and 4.4% more when sampling, with standard errors of 1.5 and 1.4 points ([commit](https://github.com/incoai/splash/commit/ff161839)).

Both files have the same configuration, byte for byte, so they cost the same.

## Guesses kept

Measured on 2026-12-24 on the reference Mac, by the [protocol](../../../benchmarks/qwen4-drafts.md), with UD-IQ4_XS. Four replies of 1,024 tokens were sampled as the launch does and four were generated at temperature 0, half code and half prose. Each group has 4,060 starts. Every token is reasoning, so nothing is known about answers. The target's odds come from Splash's capture. The block's guesses come from the [scalar reference](compute/REFERENCE.md) with int8 keys and values. Each draft uses the best of three cuts of its odds, 0.9, 0.95 and 1, chosen on these same texts. The best trees are chosen on them too, so all the figures are a little high. RadixArk's trees with 4 children were scored at 0.9 only.

Tokens per pass:

| Guesses of a pass | Block | RadixArk | incoai |
| --- | --- | --- | --- |
| Sampled, one guess | **1.74** | 1.69 | 1.70 |
| Sampled, chain of two | 2.09 | 2.10 | **2.12** |
| Sampled, chain of seven | 2.21 | 2.58 | **2.63** |
| Sampled, best tree of 16 checked rows | 2.64 | 2.93 | **3.00** |
| Temperature 0, one guess | **1.77** | 1.71 | 1.73 |
| Temperature 0, chain of seven | 2.29 | 2.84 | **2.86** |
| Temperature 0, best tree of 16 checked rows | 2.76 | **3.36** | **3.36** |

Gains over incoai's draft, with 95% intervals:

| | Block | RadixArk |
| --- | --- | --- |
| Sampled, one guess | +2.6% (1.8 to 3.3) | |
| Sampled, chain of two | -1.6% (-3.0 to -0.2) | |
| Sampled, chain of three | -7.7% (-9.7 to -5.7) | |
| Sampled, chain of seven | -15.8% (-18.8 to -13.0) | -2.0% (-2.8 to -1.1) |
| Sampled, best tree of 16 rows | -11.9% (-15.0 to -9.1) | -2.0% (-2.9 to -1.1) |
| Temperature 0, chain of seven | -20.2% (-25.2 to -15.3) | -0.7% (-2.1 to 0.7) |

- **The block wins the first guess only.** When sampling it keeps 75% of the first guesses, against 71% for incoai's draft. Once the guess before was kept, it keeps 50% of the second ones and 28% of the third ones, against 65% and 62%. The [reference](compute/REFERENCE.md#the-prediction-block) feeds the block's own streams into its next step, as llama.cpp does, and equals llama.cpp on a tiny model.
- **incoai's draft is ahead of RadixArk's** when sampling, at no extra cost. At temperature 0 these texts show no difference.
- **Code against prose.** With incoai's draft and the sampled chain, code gets 2.88 tokens per pass and prose 2.41. The block gets 2.29 and 2.14.

Three checks support the DFlash2 figures. Splash served RadixArk's draft in [issue #42](https://github.com/ddonofrio/lwie/issues/42) with medians of 2.49 and 2.76 tokens per cycle on the two code prompts and 2.08 and 2.21 on the two of prose, sampled, at about four checked rows. The score gives 2.34 for a chain of three over the four texts. On eight starts the FP32 draft and Splash's own share at least 98.6% of the odds at each of 40 compared positions, 99.6% on average, and have the same first choice at 39. In the sampled texts 0.4% of the tokens are outside the target's odds. At temperature 0, 4.4% of the reply's tokens are not the first choice of Splash's repeated run. The score counts the tokens that the reply holds, so it does not use that run.

## What it means in time

A draft wins when it gives more tokens per second:

`tokens per second = tokens per pass / (time of the target's pass + time of the draft)`

LWIE has no Qwen4 engine to time yet, so this is an estimate with Splash's times. [Issue #44](https://github.com/ddonofrio/lwie/issues/44) measured a cycle of `R` checked rows, DFlash2 included, at about 18.10 + 0.86·R ms, of which the draft is 1.77 ms. The block's time is taken as its bytes at the chip's full 307 GB/s. No kernel is that fast, so this favors the block. Each draft uses its best tree for these times.

| Draft | Best shape when sampling | Tokens per second, estimate |
| --- | --- | --- |
| incoai | 5 checked rows, chain of four | 111 |
| RadixArk | 6 checked rows, four levels | 110 |
| Block, 96,064 head rows | 5 checked rows, two levels | 103 |
| Block, 16,384 head rows, if they lost no guess | 5 checked rows, two levels | 107 |
| Block, if its guesses took no time at all | 5 checked rows, two levels | 111 |

**Even a block that cost nothing would only equal incoai's draft.** A faster target pass makes the time of the draft weigh more, which is worse for the block.

## The block beside DFlash2

DFlash2 scores its later guesses after whatever token comes before them, so the block can take part in the first guess only. [combined_drafts.py](../../../benchmarks/combined_drafts.py) scored that with incoai's draft on the same records. **It keeps more guesses, and whether it pays is open.**

DFlash2 names 16 candidates for the first guess. When the block only chooses among them, it needs 16 rows of the head instead of 96,064. Its guess then reads 57.5 MB instead of 219 MB. The block must also read each emitted token, 57.5 MB each.

| First guess, sampled text | First guess kept | Tokens per pass | Checked rows | Speed against incoai's draft alone, estimate |
| --- | --- | --- | --- | --- |
| DFlash2 alone | 71.2% | 2.49 | 5 | |
| The block over 96,064 rows | 75.0% | 2.66 | 6 | -1.5% |
| The block among the 16 candidates | 75.0% | 2.66 | 6 | +0.7% |
| The average of both odds over the 16 candidates | 74.9% | 2.67 | 6 | +1.0% |
| DFlash2 first, then the block's choice among the 16 where it differs | 81.2% by either | 2.62 | 5.4 | +1.3% |
| The block's choice among the 16 first, then DFlash2's where it differs | 82.3% by either | 2.63 | 5.4 | +1.9% |

Each line has its best shape for these times and the better of the cuts tried. The block's record holds its 20 best tokens, so a candidate outside them counts as never chosen. A second guess at the root costs a row only in the 39% to 40% of the passes where the two drafts differ. At temperature 0 the last line gives +1.6%, and the line of DFlash2 first gives fewer tokens per pass than two guesses of DFlash2.

- **The estimate favors the block**, because it reads the block's bytes at the chip's full rate and leaves out the start of its passes. The gains of up to 2% are smaller than that error.
- **Reading the emitted tokens is the larger part of the cost.** If the target's own pass could compute the block's rows as one more block, the last line would reach about +3%. That is a question of design.
- **A faster target pass** makes these costs weigh more, as for the block alone.
- **Memory.** Both drafts take 594 MB more than DFlash2 alone.

The time of one block in an engine of LWIE settles it. The first engine does not need it.

**Changing between the block and DFlash2** at each start is another idea for later. With full knowledge of the text to come it could give 9% more tokens per pass than incoai's draft alone, for chains of seven. A real rule would get less, with the same extra memory.

## The choice

| Option | Gain | Cost |
| --- | --- | --- |
| incoai's DFlash2 | The most tokens per pass, 2% over RadixArk's when sampling | A download of 0.79 GB. 405 MB of memory |
| RadixArk's DFlash2 | The launch already uses it, so nothing changes against the baseline | 2% fewer tokens per pass when sampling. The same memory |
| The model's own block | Nothing else to download: the model's file holds it | About 8% fewer tokens per second with 96,064 head rows, by the estimate that favors it. 189 MB more memory than DFlash2 |

The figures favor incoai's draft. The choice is the maintainer's.
