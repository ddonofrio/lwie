# The prediction block against DFlash2

[Back to the module](README.md) · Investigation [QWEN4-16](../../../.agents/investigations/qwen4-16.md) · [How the guesses are counted](../../../benchmarks/qwen4-drafts.md)

Qwen4-35B-A3B carries its own prediction block, `blk.40`. The maintainer's Splash launch uses another draft, RadixArk's DFlash2. [Issue #50](https://github.com/ddonofrio/lwie/issues/50) asks which one gives more tokens per pass and at what cost. This note has the cost. **How many guesses each one gets kept is not measured yet**, so it chooses neither.

All figures here are computed from tensor sizes and from reading code. Nothing was timed. MB is 10⁶ bytes. Splash is read at `4250b8664936b2cfb21d556bea517c9dfe1961a8`.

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

Splash 1.9.1 no longer names RadixArk's draft for this model. Since 1.8.0 its default is `incoai/Qwen4-35B-A3B-DFlash2`, a fine-tune of it with the same layout ([`families.py`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/install/families.py)). The launch keeps RadixArk's. The tool here can score the other one without changes if its weights are downloaded. Splash measured it on 49 prompts with another file of the model, UD-Q4_K_M: 4.0% more tokens per pass at temperature 0 and 4.4% more when sampling, with standard errors of 1.5 and 1.4 points ([commit](https://github.com/incoai/splash/commit/ff161839)). Nobody has measured it here.

## What the result must show

A draft wins when it gives more tokens per second, not more tokens per pass:

`tokens per second = tokens per pass / (time of the target's pass + time of the draft)`

The acceptance run gives the first number for each depth and tree. The times come from [issue #44](https://github.com/ddonofrio/lwie/issues/44), [#49](https://github.com/ddonofrio/lwie/issues/49) and [#52](https://github.com/ddonofrio/lwie/issues/52). If each draft wins on some text, `most_gain_of_switching` tells whether changing between them could pay for holding both.

The choice of the draft is the maintainer's, with these figures in front of them.
