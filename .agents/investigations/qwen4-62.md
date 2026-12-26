# QWEN4-62 · Does the draft guess faster from a short list of tokens?

**Status.** Open · **Stage.** Prototype · **Scope.** DFlash2 for Qwen4-35B-A3B on Apple M5 Pro, one sequence · **Opened.** 2026-12-24

> **The times and speeds of this entry are provisional.** They were taken before [the rule for steady timing](../../benchmarks/steady.md), and no run has its verdict. The counts of tokens stand.

## Reason

[Issue #141](https://github.com/ddonofrio/lwie/issues/141) asks to take the draft's read of the target's head out of the cycle, or most of it. The draft only ranks tokens there, and the target tests each guess.

## Explanation

| Field | Record |
| --- | --- |
| Observation | In 8 recorded replies of 1,015 starts each, 96% of the starts read 95,744 tokens of the head and 4% read all. None took the middle range. That is 161 MB in most runs, beside about 150 MB of the draft's own matrices |
| Mechanism | Most next tokens are frequent, or in the text, or among the target's best after an earlier token. A run that scores only those reads 28 to 35 MB. Competing explanation: the head runs beside or behind other work, so fewer bytes save less time than they need alone, or the lost guesses cost more |
| Prediction | The draft run is at least 0.3 ms shorter, and the tokens of a pass fall by less than 1% |
| Limit of the gain | 0.44 ms a cycle at the 307 GB/s that Apple states |
| Control | Splash's ranges without a list, which is arm `l` of the program |
| Inputs | The records of issue #121 for the lists. The texts and captures of issue #43 and the prompts of issue #42 on the Mac |
| Invariants | A listed token has the score that the whole head gives, bit by bit. No token is a candidate twice. The list never changes which text is right, only the guesses. A seed repeats its text |
| Falsifier | A time a token that is not lower with the list |
| Measurement | `examples/draft time`: each range with no list, 1,024 and 4,096 tokens, and with 64 new rows. `examples/speculate`: arms `1x4` and `1x4l`, in the order ABBA, when sampling and at temperature 0 |
| Decision | On by default if the time a token is lower. If it wins for one kind of text only, it stays on only there |

## Scores in the replay

All of it is modeled with the costs of issue #121 and 1.79 ms for the whole head. "Kept" is the share of the text's next tokens among the draft's 16 that the list still holds, when sampling.

| List | Tokens | Kept | Speed, sampled |
| --- | ---: | ---: | ---: |
| The text | 548 | 76% | −18.5% |
| The text and the best 20 | 2,950 | 96% | −1.0% |
| Lowest 16,384 IDs | 16,704 | 92% | −4.3% |
| Lowest 16,384 IDs and the text | 16,749 | 96% | −0.4% |
| Lowest 8,192, the text and the best 20 | 10,117 | 99% | +1.7% |
| **Lowest 16,384, the text and the best 20** | 17,888 | 99% | **+2.3%** |
| Lowest 32,768, the text and the best 20 | 33,850 | 100% | +2.1% |

| Misses allowed among the last 32 tokens | Sampled | Temperature 0 |
| --- | ---: | ---: |
| None | +1.6% (+1.2 to +1.9) | +0.9% (−0.2 to +1.8) |
| **One** | **+2.1% (+1.7 to +2.6)** | **+1.3% (+0.2 to +2.2)** |
| Two | +2.2% (+1.6 to +2.7) | +0.7% (−0.4 to +1.8) |

- Tokens that the draft ranked high in earlier runs add nothing. It can only rank tokens that it already reads.
- A start of the reply on the larger range did not beat the rule.
- At temperature 0 the records lack the target's best 20. Those of the model's own block stand in for them, which gives 0.4 points less when sampling.
- The list and the rule were chosen on the replies that score them, which favors the winner a little.
- The scores do not have the flatter odds that the loop now draws from.

## Times on the Mac mini

Commit 01605af7 with one import added, on 2026-12-25. `draft time`, median of 101 runs, in ms. The columns are the tokens of the list. New rows are those that the run copies.

| Range | No list | 1,024 | 4,096 | 4,096, 64 new |
| --- | ---: | ---: | ---: | ---: |
| 16,384 | 1.762 | 1.768 | 1.790 | 1.799 |
| 95,744 | 2.327 | | 2.357 | |
| 148,288 | 2.703 | | | |
| All | 3.417 | | | |

`speculate` over the four prompts of issue #42, 1,024 tokens, with the lowest 16,384 IDs and the list against Splash's ranges:

| | Sampled, list | Ranges | Temperature 0, list | Ranges |
| --- | ---: | ---: | ---: | ---: |
| Replies | 24 | 24 | 8 | 8 |
| ms of the draft in a cycle | 1.87 | 2.40 | 1.86 | 2.43 |
| ms a cycle, 2 rows | 17.11 | 17.58 | 17.11 | 17.57 |
| ms a cycle, 4 rows | 20.92 | 21.34 | 20.91 | 21.33 |
| ms a cycle, 8 rows | 25.06 | 25.34 | 25.21 | 25.29 |
| Tokens a cycle | 2.531 | 2.593 | 2.664 | 2.737 |
| ms a token | 8.137 | 8.225 | 8.004 | 7.909 |

**The gain in replies is modeled and not measured.** The rate does not decide. The mean difference of the 24 sampled pairs is −0.09 ms a token with a standard error of 0.10, and that of the 8 pairs at temperature 0 is +0.09 with 0.16. Also at temperature 0 the replies of a pair differ, because another tree rounds in another way.

## Scores again, with the measured times

The replay reads equal texts in both arms, so it can tell 1% apart. It takes the cycles measured above, the draft's times by the line between the timed ranges, and the loop's flatter odds when sampling. The low figure counts 85% of the draft's saving, as the cycles of 2 and 4 rows show. Cycles of 8 rows saved less. With 78%, the mean over all sampled cycles, the default gives about +1.2%.

| First range, one miss allowed | Tokens lost a cycle, sampled | Speed, sampled | Speed, temperature 0 |
| --- | ---: | ---: | ---: |
| 8,192 | 3.5% | +0.4% to +0.8% | +0.6% to +1.0% |
| 16,384 | 1.7% | +1.4% to +1.8% | +0.8% to +1.1% |
| 24,576 | 1.4% | +1.3% to +1.7% | +0.9% to +1.3% |
| **32,768** | 0.9% | **+1.4% to +1.7%** | +0.8% to +1.2% |

At 32,768 the 95% intervals are +1.0% to +2.0% when sampling and 0.0% to +1.9% at temperature 0. The loss is a little too high, because the replay puts no token in the place of one that the list lacks and the device does.

## Times of the default

Commit c66b1d9c on the Mac mini, 2026-12-25, with the draft forms of QWEN4-72 and the faster pass. The device tests of the draft and the loop pass there. `draft time`, median, in ms:

| Range | No list | 1,024 | 4,096 | 4,096, 64 new |
| --- | ---: | ---: | ---: | ---: |
| **32,768** | 1.076 | 1.092 | 1.114 | 1.137 |
| 95,744 | 1.525 | | 1.562 | |
| 148,288 | 1.901 | | | |
| All | 2.616 | | | |

`speculate`, sampled, two visits of each of the four prompts, 8,184 tokens in each arm:

| | List | Ranges |
| --- | ---: | ---: |
| ms of the draft in a cycle | 1.15 | 1.62 |
| ms a cycle, 2 rows | 15.77 | 16.31 |
| ms a cycle, 4 rows | 18.26 | 18.67 |
| ms a cycle, 8 rows | 21.41 | 21.96 |
| Tokens a cycle | 2.616 | 2.611 |
| ms a token | 7.21 | 7.49 |

The 8 pairs differ by −0.27 ms a token on average, with a standard error of 0.20. So they decide nothing, and they cannot tell a loss of 0.9% of the tokens of a cycle from none.

The replay with these times (a run of 1.115 ms with the list) gives **+1.4% to +1.7%** when sampling, with intervals from +1.0% to +2.0%. At temperature 0 it gives +0.8% to +1.2%, and the lower interval still touches zero.

**Decision.** The list is on when sampling, with 32,768 IDs. At temperature 0 it stays off: the interval touches zero, the target's best 20 are missing in those records, and the replies measured there were no faster.

## Evidence

- [The rule and the table](../../modules/apple-m5-pro/qwen4/draft.md#fewer-tokens-to-score)
- Code: [the list](../../modules/apple-m5-pro/qwen4/compute/src/draft/list.rs), [the run](../../modules/apple-m5-pro/qwen4/compute/src/draft/run.rs) and [the loop's side](../../modules/apple-m5-pro/qwen4/compute/src/speculation/device.rs)
- Tests: [the list](../../modules/apple-m5-pro/qwen4/compute/tests/draft.rs) and [its scores against those of the whole head](../../modules/apple-m5-pro/qwen4/compute/tests/draft_run.rs)
- Raw output on the Mac mini: `~/lwie-token-selection-results`
- The program that writes the lists as arms of the replay: [draft_lists.py](../../benchmarks/draft_lists.py). It gives byte for byte the guesses behind the last table, and its times.
- **Missing.** The replay itself and its records are not in the repository. They are in the project's files, folder `issue-121`: `replay.bundle` at commit 097336ad and `replay-records.tgz` (SHA-256 `b24b4656…ccc41`).

### Score the lists again

Unpack the records into `RECORDS`, build the example `replay` at that commit, and save this table of costs as `costs.json`. It has the cycles of the comparison above, less the draft's run:

```json
{"pass": {"1": 12.89, "2": 14.92, "3": 17.31, "4": 18.7, "5": 19.95, "6": 20.85, "7": 21.65, "8": 22.65, "9": 25.35, "10": 26.05, "11": 26.75, "12": 27.35, "13": 27.95, "14": 28.45, "15": 28.95, "16": 29.35}, "draft": 2.35, "rest": 0.3}
```

```sh
python benchmarks/draft_lists.py RECORDS/sampled SAMPLED
python benchmarks/draft_lists.py RECORDS/greedy GREEDY --best block
replay SAMPLED costs.json SAMPLED/arms.json 256 > sampled.jsonl
replay GREEDY costs.json GREEDY/arms.json 64 > greedy.jsonl
python benchmarks/replay_report.py sampled.jsonl
python benchmarks/replay_report.py greedy.jsonl
```

The last scores take `--lowest 32768 --timed 32768 1.115 95744 1.525 248320 2.616`, 256 replays, and these costs:

```json
{"pass": {"1": 12.75, "2": 14.38, "3": 15.87, "4": 16.78, "5": 18.03, "6": 18.36, "7": 19.0, "8": 20.12, "16": 26.3}, "draft": 1.62, "rest": 0.3}
```

`replay_report.py` comes with the replay. With 64 replays of the sampled texts, the speeds come out up to 0.2 points apart. Another set of ranges or misses needs `--lowest` and `--misses`.

## History

- 2026-12-24 · Opened with the count and the scores. The kernels ran only in the emulation of the GPU on Linux, where listed tokens got the bits of the whole head. The test failed, as it should, for each of six errors put into the code.
- 2026-12-25 · Timed on the Mac mini. The draft run is 0.54 ms shorter, more than the 0.3 ms of the prediction and the 0.44 ms of the limit, so the head reads below the stated rate. The tokens of a cycle fall by 1.7% with the first list and not by less than 1%. A first range of 32,768 IDs keeps that part of the prediction.
- 2026-12-25 · After the review: a text shorter than the one that the list followed starts the list again, where it stopped the process before. The loop never gives one today. `List::fits` had no caller here and is gone. The cycle without handoffs of issue #123 brings it back together with its caller, which asks whether a run encoded early still fits.
- 2026-12-25 · The default was timed on the Mac mini. A run is 0.39 to 0.43 ms shorter and a cycle about 0.5 ms.

## Next step

Score temperature 0 on the replies that issue #121 records with the target's best 20, and turn the list on there if the interval stays above zero. About 100 pairs of replies would tell a gain of 1.5% from none.
