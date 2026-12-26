# What a verify row costs by its place

[Back to the module](README.md) · Investigation [QWEN4-59](../../../.agents/investigations/qwen4-59.md) · [Which guesses are worth their time](guessing.md) · [The verify pass](verify-pass.md)

A row of a verify pass costs the experts that no row before it uses. **A second child of a row brings 16% to 37% fewer of them than a deeper row at the same place in the pass.** A loop that knows this is modeled to be 0.2% to 0.4% faster when sampling. The counts come from recorded routes. The speeds are modeled, and nothing here ran on the Mac.

## New experts by place

Mean new experts in a block, over 80 places where the draft's guess was refused. The rows before are a chain of kept tokens. "Deeper" goes on with the chain. "Beside" is the refused guess, which shares its parent with a row of the chain.

| Row of the pass | Deeper | Beside | Difference | Standard error |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 3.75 | 3.16 | 0.59 | 0.15 |
| 4 | 3.37 | 2.64 | 0.73 | 0.12 |
| 5 | 3.03 | 2.30 | 0.73 | 0.10 |
| 6 | 2.84 | 1.97 | 0.87 | 0.11 |
| 7 | 2.64 | 1.76 | 0.88 | 0.12 |
| 8 | 2.49 | 1.61 | 0.88 | 0.13 |
| 9 | 2.37 | 1.49 | 0.88 | 0.14 |

The second row brings 4.6 if it is kept and 4.8 if it is refused.

- **What rows share, of eight experts:** siblings 3.9, a row and its parent 3.4, a row and its parent's sibling 3.2, a row and its grandparent 2.7.
- **Code and prose:** at the third row the difference is 0.67 on code and 0.51 on prose.
- **Blocks:** the first ten bring the most new experts. The difference is there in every quarter of the model, from 0.37 to 0.93.
- **The timed trees agree.** In the verify pass, row 6 has no sibling before it and brings 2.86 new experts. Rows 5 and 7 have one and bring 2.27 and 1.87.

```sh
python benchmarks/row_experts.py TEXTS BRANCHES
```

Both are records of the exact reference: the replies, and the same replies up to a refused guess with the draft's branch after it.

## The price

A new expert in all 40 blocks costs **0.23 ms**. It is the slope of the measured trees less the measured copies of one token, by the experts between them. At 1, 2, 4, 8 and 16 rows it misses the tree's time by 0.11, 0.21, −0.06, −0.20 and 0.12 ms.

The price of a row is the time that its number of rows adds, plus or minus 0.23 ms times the difference above. The sign depends on which kind the timed tree had at that place, so the timed trees keep their measured time. The loop takes a row if its chance is at least its price times the tokens per millisecond, and takes first the row with the most to spare.

## Scores

Modeled speed against one price for each number of rows, at 0.11 tokens a millisecond, with 256 replays of each text. Every arm pays for the shape of its trees. The 95% interval is in brackets.

| Rate, prices | Sampled | Sampled, with misses | Temperature 0 | Temperature 0, with misses |
| --- | ---: | ---: | ---: | ---: |
| 0.10, one | −0.1% | −0.2% | 0.0% | +0.4% |
| 0.10, two | +0.1% | +0.2% | +0.5% | +0.2% |
| 0.11, two | **+0.2%** (0.0 to 0.3) | **+0.4%** (0.3 to 0.5) | −0.2% (−1.0 to 0.7) | +0.2% (−0.4 to 0.9) |
| 0.12, one | −0.1% | +0.2% | −0.6% | −0.2% |
| 0.12, two | +0.2% | +0.4% | −0.3% | −0.4% |
| 0.13, one | −0.1% | +0.1% | −1.5% | −0.6% |
| 0.13, two | 0.0% | +0.3% | −1.4% | −0.2% |

"With misses" adds 0.17 ms a row, and 0.05 ms for each new expert, for what a long reply reads from the SSD. At temperature 0 the texts are the noise: more replays do not narrow it.

If a new expert cost twice as much, the two prices would gain 0.6% when sampling.

## Why nothing finer

The new experts of a fourth row vary by 0.9 from token to token. The experts that the same token used last time tell a quarter of that variance, for the 85% of tokens that were seen before. The replay gave each row a price of its own with that spread:

| What the loop knows, sampled | Speed |
| --- | ---: |
| Whether a sibling stands before the row | +0.2% |
| Also what the same token used last time | +0.3% |
| Also the exact new experts of every row, which it cannot know | +0.45% |

At temperature 0 none of them can be told from nothing. So a record of every row on the Mac could not find more than a few tenths of a percent, and the option for it was not built. The rows are few: a cycle has 4.7, and 12% of them have a sibling before them.

The arms are in `benchmarks/replay/`: [resident experts](../../../benchmarks/replay/arms-siblings.json) with [their table](../../../benchmarks/replay/costs-measured-siblings.json), and [with misses](../../../benchmarks/replay/arms-siblings-misses.json) with [theirs](../../../benchmarks/replay/costs-measured-misses-siblings.json).
