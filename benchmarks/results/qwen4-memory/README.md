# Qwen4's memory beside Splash's

[Back to the results](../README.md) · Journal entry [QWEN4-93](../../../.agents/investigations/qwen4-93.md) · [The memory plan](../../../modules/apple-m5-pro/qwen4/compute/README.md#memory-plan) · [Issue #241](https://github.com/ddonofrio/lwie/issues/241)

**A smaller expert store now keeps the process [below Splash's](#below-splashs-at-every-length).** The rest of this page is the step before it.

**LWIE's peak was 0.90 to 0.94 GB above Splash's up to 32,000 tokens, inside the 1 GB that the project allows.** Before, it was 1.12 to 1.35 GB above. No loss of rate is shown.

Measured on 27 December 2026 on a Mac mini with M5 Pro and 24 GiB through the SDK, with the DFlash2 draft and replies of up to 1,024 tokens. The testbed of [the steady rule](../../steady.md) accepted all 36 processes of the three runs. GB is 10⁹ bytes.

## Peak of the process during a request

| Prompt, tokens | Splash | LWIE before | LWIE now | Now, above Splash |
| ---: | ---: | ---: | ---: | ---: |
| 82 | 17.87 | 19.22 | **18.78** | 0.91 |
| 4,037 | 17.89 | 19.23 | **18.79** | 0.90 |
| 32,033 | 18.12 | 19.24 | **19.06** | 0.94 |

Medians of eight requests in four processes. Splash's figures come from the comparison of [pull request 135](https://github.com/ddonofrio/lwie/pull/135), at the same lengths but for the shortest, which had 49 tokens there. Longer contexts were not measured with the change. The plan gives them as many bytes as before, which was 0.39 GB above Splash at 100,000 tokens and level at 129,000.

The highest visits are 18.79, 18.83 and 19.06 GB. Over its whole life, the load included, a process reached 19.14 GB at most, against 19.41 before.

## What changed

1. The token embedding and the two tables that link the draft's guesses stay in their files. LWIE holds the rows it used last, 30 MB in place of 604. A pass needs few of them.
2. 434 MB of the ceiling stay unused up to 12,288 tokens. Longer contexts take them for keys and values, so the expert store keeps its slots for longer.

The store has 9,414 slots on the shortest prompt (9,332 before), 9,376 at 4,037 tokens (9,280) and 9,361 at 32,033 (9,088).

## Rate

Change against the form before in the same run, in percent. Each visit is paired with the mean of the other form for the same text and seed. The brackets hold the means of the lowest and the highest process.

| Prompt, tokens | Time of a cycle, tables not yet in the file cache | Time of a cycle, tables read once after the load |
| ---: | ---: | ---: |
| 82 | +0.31 (+0.20 to +0.42) | -0.09 (-0.30 to +0.32) |
| 4,037 | +0.23 (+0.06 to +0.44) | +0.02 (-0.30 to +0.75) |
| 32,033 | -0.54 (-0.68 to -0.43) | Not run |

- **The first form lost 0.2% to 0.3% on short contexts.** Two runs of 12 processes agree. The likely cause is that rows came from the SSD.
- **The module now reads the tables once after a load.** Then the system's file cache has them, in memory that it can take back at any time. The loss is gone in the mean of four processes. Equal processes of the old form differ by up to 0.19%.
- **One of these four processes was slower,** by 0.32% and 0.75%. It also had the most slow reads of the draft's rows, 195 of 6,766. The three others were 0.07% to 0.30% faster. When other programs need the memory, the cache can lose the rows.
- **On the host** a guess takes 0.04 ms for its links when the cache has them.
- **The first token** comes 12 to 19 ms earlier for 82 tokens in the medians of the three runs. The ranges overlap in the last one. At 4,037 tokens it is level. At 32,033 it takes 11.29 s against 11.35, and the ranges overlap.
- All replies are equal in both forms.

Two runs also had three [copies of the conversation](../qwen4-prefix-reuse/README.md), before the tables went into the file cache. A cycle then took 0.71% and 0.92% longer at 4,037 tokens than in the old form without copies. One copy, timed after that change, [shows no loss](../qwen4-prefix-reuse/README.md#one-copy). It is on by default and takes 50 of these 434 MB, so 384 MB stay unused now and the peaks above grow by 0.05 GB.

## When the file cache loses the tables

**A cycle then took 0.8% to 1.6% longer, for as long as the process ran.** Another program that reads large files is enough. [Issue #243](https://github.com/ddonofrio/lwie/issues/243) checked it on 28 December 2026 with five texts, each read once by twelve processes in mirrored order, all accepted. In two of the arms another program read 14 GB before every reply, which left under 2% of the tables in the cache.

**LWIE now reads a lost table again.** After 16 slow reads of a table, a thread reads all of it from the SSD beside the reply, at most once in 5 seconds. The process grows by a buffer of 1 MB while it reads. The change of the time of a cycle, in percent, against processes without the other program:

| Text | Table read again, mean of four processes | Without that | Without that, visits with a slow SSD left out |
| --- | ---: | ---: | ---: |
| `prose` | +0.38 | +0.78 | +0.78 |
| `code-new` | +0.56 | +3.74 | +1.50 |
| `prose-new` | +0.56 | +1.63 | +1.63 |
| `code`, 4,037 tokens | +0.46 | +1.61 | +1.59 |
| `code`, 82 tokens | +0.45 | +3.06 | +1.18 |

- **Here every reply starts with the tables lost,** so these are the highest costs. When the cache loses them once, only the reply that meets it pays the first column.
- **Five visits had a slow SSD.** The other program needed 2.4 to 3.0 s for its 14 GB there and 2.0 s in the 35 others. Four of the five fell on the processes that did not read the tables again. The choice to leave them out came after the run. Without them, the first column is 0.00 for `prose` and the same for the rest.
- **The cache also loses rows without another program.** In a run before, the share of the embedding in the cache fell to 66% and 5% within five replies. With the change it stayed over 83%, and each table was read again once or twice in a process.
- **Equal processes** differ by up to 0.22%. The first token shows no difference beyond the spread of equal processes when the five visits are left out. All replies are equal.

## Below Splash's at every length

**A smaller expert store keeps LWIE's process below Splash's memory from short prompts to 129,000 tokens, and costs 0.6% to 4.7% of the generation rate.** The first token comes 0.03 to 0.07 s later on short prompts and does not change from 4,800 tokens on. It is [the module's default](../../../modules/apple-m5-pro/qwen4/plugin/README.md), a `memory_ceiling` of 19800000000 and a `short_saving` of 1311375360. The store then keeps about 8,700 slots at every length, and the process grows with keys and values alone.

Measured on 28 December 2026 at commit `3988e76c4` on the Mac mini, six processes in the order A B C C B A, all accepted by the testbed. Each reply has 1,024 tokens, and the three forms gave equal replies. Means of two visits, which differ by 0.6% at most:

| Prompt | Tokens | Larger store of before, tokens/s | Smaller store | Loan of the image model's room |
| --- | ---: | ---: | ---: | ---: |
| Code, first request of a process | 4,805 | 145.6 | 139.4 (-4.3%) | 145.4 (-0.2%) |
| Code | 32,033 | 173.3 | 167.2 (-3.5%) | 173.4 (+0.1%) |
| Prose | 31,082 | 117.7 | 114.3 (-2.9%) | 117.6 (-0.1%) |
| Code | 100,030 | 136.4 | 133.2 (-2.3%) | 138.5 (+1.5%) |
| Prose | 110,167 | 120.1 | 118.9 (-1.0%) | 121.6 (+1.2%) |

Memory in GB, beside Splash's of [the comparison](../qwen4-beside-splash/README.md) on the same day. Splash did not run in this turn, and its lengths are 4,000, 32,000 and 100,000 tokens:

| Tokens | Process: before | Smaller store | Loan | Splash | Wired: before | Smaller store | Loan | Splash |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,805 | 18.85 | **17.71** | 18.86 | 17.95 | 18.46 | 17.26 | 18.39 | 17.04 |
| 32,033 | 19.12 | **17.96** | 19.13 | 18.13 | 18.78 | 17.53 | 18.68 | 17.29 |
| 100,030 | 19.25 | **18.70** | 19.86 | 18.85 | 18.94 | 18.31 | 19.44 | 18.00 |

- **First token.** 1.67 s, 10.9 s and 36.1 s with every store. The largest difference of a mean is 0.4%.
- **Beside Splash.** The comparison had LWIE's rate 45% higher at 4,000 tokens, 31% at 32,000 and 15% at 100,000. With these losses taken off it stays about 39%, 27% and 13% higher. That is arithmetic across two runs. At 100,000 tokens the ranges almost touched already.
- **Wired memory stays above Splash's,** by 0.22 to 0.44 GB. [A store of about 8,470 slots](#a-store-for-wired-memory-too) is level with it.
- **The loan passes the ceiling.** It gives keys and values 700 MB of the room that waits for an image model, so long contexts keep their slots. One of its processes reached 20.042 GB, over the ceiling of 20.03. Swap did not grow.
- **The whole life of a process,** the load included, reached 18.84 GB with the smaller store and 19.40 with the one of before.

### Short prompts and 129,000 tokens

Four more processes with the same binaries, in the order large, small, small, large, all accepted, with equal replies and level swap. Medians of two visits:

| Prompt | Tokens | tokens/s, larger store | tokens/s, smaller | First token, s, larger | smaller |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code, first request of a process | 82 | 160.9 | 153.4 (-4.7%) | 0.287 | 0.339 |
| Code | 82 | 151.8 | 150.9 (-0.6%) | 0.109 | 0.142 |
| Prose | 74 | 135.4 | 132.3 (-2.3%) | 0.137 | 0.210 |
| Prose | 129,242 | 104.9 | 103.5 (-1.3%) | 48.27 | 48.23 |

| Prompt | Process, GB: larger | Smaller | Splash | Wired, GB: larger | Smaller | Splash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code, 82 | 18.83 | **17.67** | 18.02 | 18.52 | 17.20 | 16.97 |
| Prose, 74 | 18.83 | **17.72** | 17.88 | 18.49 | 17.23 | 16.98 |
| Prose, 129,242 | 19.27 | **19.02** | 19.30 | 18.85 | 18.75 | 18.31 |

- **The first token of a short prompt is the new cost,** 0.03 s on code and 0.07 on prose. The comparison has Splash at 0.51 and 0.35 s with its own short prompts, so LWIE stays well ahead. The likely cause is that a smaller store holds fewer of the experts that the next prompt needs, which these runs do not separate.
- **The texts differ from the comparison's.** Splash's figures for 129,000 tokens are of a code text, and its short prompts have fewer tokens. The long reply here ends by itself after 871 tokens.
- **Over its whole life** a process reached 19.13 GB with the smaller store and 19.41 with the larger one.

### A store for wired memory too

**About 8,470 slots bring wired memory level with Splash's, not clearly below it, and cost 2.1% to 5.8% of the rate.** That is 1.1 to 1.7 points more than the default. It takes a `memory_ceiling` of 19440000000.

Measured later on the same day with the same binaries and texts, in the order small, larger store, small. All three processes were accepted, and the replies equal those of the run above. One more process, of a try that stopped early, was accepted and gives the same figures. It counts in the ranges of wired memory alone.

| Prompt | Tokens | tokens/s, larger store | tokens/s, 8,470 slots | Process, GB | Wired, GB | Splash: process | Splash: wired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code, first request of a process | 4,805 | 146.1 | 137.6 (-5.8%) | 17.33 | 16.87 to 17.06 | 17.95 | 17.00 to 17.04 |
| Code | 32,033 | 173.6 | 164.5 (-5.2%) | 17.60 | 17.18 to 17.26 | 18.13 | 17.29 to 17.30 |
| Prose | 31,082 | 117.5 | 113.1 (-3.7%) | 17.56 | 17.14 to 17.22 | | |
| Code | 100,030 | 135.9 | 131.3 (-3.4%) | 18.34 | 17.96 to 18.03 | 18.85 | 17.99 to 18.02 |
| Prose | 110,167 | 120.0 | 117.5 (-2.1%) | 18.49 | 18.01 to 18.07 | | |

- **The two series do not read wired memory quite alike.** The larger store holds 0.10 to 0.16 GB less here than in the comparison with Splash, with the same settings. By the comparison's reading this store would stand about 0.1 GB above Splash, so a sure lead needs a smaller one.
- **The lead in rate** would be about 37% at 4,000 tokens, 24% at 32,000 and 11% at 100,000, by arithmetic across runs. At 100,000 the ranges of the two engines overlapped even with the larger store.
- **The first token** differs by 0.4% at most.

### Experts missed by size

Experts missed for each row that a reply reads, in the 1,024 tokens after the prompt. An earlier reply comes before it, and 576 slots come back empty from the prompt. Counted on 28 December 2026 with [store_sizes](../../../modules/apple-m5-pro/qwen4/compute/examples/store_sizes.rs) over recorded routes, without a device:

| Text | Tokens before | Slots of before | 8,704 slots | 8,320 slots |
| --- | ---: | ---: | ---: | ---: |
| Code | 4,000 | 0.53 | 1.32 | 2.09 |
| | 32,000 | 0.65 | 1.54 | 2.45 |
| | 96,000 | 1.43 | 2.21 | 3.37 |
| Three others | 4,000 | 0.15 to 0.38 | 0.26 to 0.73 | 0.34 to 1.01 |
| | 32,000 | 0.21 to 0.30 | 0.36 to 0.53 | 0.45 to 0.75 |

- **Another rule for which expert leaves gives nothing.** Two kinds of use counts miss as many as the expert used longest ago, within 4%. A rule that knows the future would miss 5% to 28% fewer at 8,704 slots, so no rule wins back the lost slots.
- **`Options::prime`** saves 5% to 22% of the misses of a new process at 8,704 slots, and little or nothing after an earlier reply.
- **The counts are higher than the measured loss.** With 0.32 to 0.40 ms an expert and cycles of 5.5 rows they gave 6% to 9% on code and 1% to 4% on the other texts.
- **Limits.** The records have no dropped rows and no text of 129,000 tokens, and only the code text is longer than 33,024.

**Without fewer slots little is left to take,** under 0.1 GB by the sizes of the parts. Making the store wait after a prompt until the system had taken the prompt's memory back was tried and left out. Its peak at 99,000 tokens was 18.75 GB against 18.86 and 18.88, but the store then lacked 648 slots for the 20 steps after the prompt, and the usual form had stood only 0.01 GB above its own level.

No arm of these runs used `Options::prime`. [turn.sh](turn.sh) repeats the count and the comparison, and its part `ends` times short prompts and 129,000 tokens.

## Swap

In the 24 processes with one or all of the tables in their files, swap in use grew by 0.7 MB at most. In the 12 processes of the old form it grew by 1.4 MB at most. It started at 719 MB and ended at 707. These runs do not explain the growth of up to 4.4 MB that [issue #236](https://github.com/ddonofrio/lwie/issues/236) saw.

## Limits

One Mac, one short text and one code text at two lengths, two seeds each. The runs are of three commits: `cfe78480a` (374 MB unused), `080c521f1` (434 MB) and `78b1162d1` (434 MB, tables read after the load, and counters that the change does not keep). The form with the tables read after the load was not timed at 32,033 tokens, nor with a cold prompt of 512 or 100,000 tokens.

## Repeat it

[steady_turns.py](../qwen4-prefix-reuse/steady_turns.py) times the arms `o`, the old form, and `m`, the new one. The top of the file says how to run it.
