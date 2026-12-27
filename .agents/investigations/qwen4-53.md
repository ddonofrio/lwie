# QWEN4-53 · Do guesses copied from the request's own text make generation faster?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, replies that repeat their text · **Opened.** 2026-12-24

## Reason

[Issue #122](https://github.com/ddonofrio/lwie/issues/122), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). Splash has made such guesses since 1.7.0, and LWIE's loop did not.

## Explanation

| Field | Record |
| --- | --- |
| Observation | On two other models at temperature 0, Splash found a match in 8,670 of 17,419 cycles, and the target took the first copied token 55% and 61% of the time after three equal tokens (4250b866, `runtime/model/LookupProposals.hpp:29-32` and `:94-103`) |
| Mechanism | A text that repeats a run of tokens often goes on as it did before. A copied token costs no draft run. It is tested without a row, and gets a row only when its chance pays for it. Competing explanation for no gain: the draft already guesses those tokens, or sampled reasoning repeats too little |
| Prediction | A small gain on the four prompts, whose replies are reasoning with little repetition, and a large one where a file of the prompt is written again |
| Limit of the gain | 15 copied tokens in a pass of 16 rows |
| Control | The same loop with `lookup` off, on the same texts |
| Inputs | The recorded sampled and greedy texts of issue #121, then the four prompts of issue #42 and one text that repeats a file |
| Invariants | The text follows the target's odds. At temperature 0 the tokens equal those of plain steps. A row never depends on what is drawn below it |
| Falsifier | No arm makes more tokens per modeled millisecond than the control, or the four prompts lose |
| Measurement | Shortest match of 3, 4, 6 and 8 tokens against none, with the replay of issue #121. On the Mac mini, the best arm against none in ABBA |
| Decision | On by default if the four prompts do not lose and the repeating text gains. If the prompts lose, on only from the match length that wins |

## Evidence

- Code: [the index](../../modules/apple-m5-pro/qwen4/compute/src/speculation/lookup.rs), [the chances](../../modules/apple-m5-pro/qwen4/compute/src/speculation/copies.rs) and [the tree](../../modules/apple-m5-pro/qwen4/compute/src/speculation/tree.rs)
- [Tests](../../modules/apple-m5-pro/qwen4/compute/tests/speculation.rs) over every draw, and [the count over recorded texts](../../modules/apple-m5-pro/qwen4/compute/examples/lookup/main.rs)
- [Explanation](../../modules/apple-m5-pro/qwen4/speculation.md#guesses-copied-from-the-text)
- **Missing at that point.** Recorded replies that repeat, every run on a device and the text that repeats a file.

## How often a copied token is right

`lookup` over the four sampled replies of about 12,000 tokens from [QWEN4-15](qwen4-15.md). Every position counts, not only those where a cycle would start. The share is of all positions of the reply.

| Match | Code 1: share, first token right | Prose 1 | Code 2 | Prose 2 |
| --- | ---: | ---: | ---: | ---: |
| 3 tokens | 9.9%, 38% | 12.2%, 26% | 11.3%, 42% | 11.5%, 60% |
| 4 or 5 | 7.4%, 53% | 6.5%, 33% | 10.0%, 52% | 14.4%, 51% |
| 6 or 7 | 2.9%, 57% | 1.0%, 43% | 4.2%, 63% | 6.7%, 74% |
| 8 to 15 | 2.0%, 68% | 0.3%, 66% | 4.4%, 72% | 10.1%, 76% |
| 16 or more | 0.1%, 53% | 0.2%, 96% | 4.4%, 95% | 0.7%, 81% |

Prose 2 falls into a loop after about 4,000 tokens, which the thread of issue #121 found. This does not say how many of these tokens the draft guesses too, so it is no gain yet.

## When copies pay

The replay of [issue #121](https://github.com/ddonofrio/lwie/issues/121) gives modeled speeds, not measured ones. The costs are the middle of the table in issue #54, with 32 repeats and 95% intervals over blocks of 128 tokens. The first two columns are the four recorded replies of 1,024 tokens, which hardly repeat.

The other columns are made texts, because no record repeats yet. Each reply is written a second time after itself, and one token in 40 or in 12 is another one. The target gives 97% to the token that comes (all of it at temperature 0), and the draft's score of that token is raised by 6. These numbers are assumptions, so the columns compare arms and say nothing about the size of the gain on a real reply.

| Arm | Temperature 0 | Sampled | Made, 0, one in 40 | Made, 0, one in 12 | Made, sampled, 40 | Made, sampled, 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Match of 3, from the start | -0.66% (-1.28 to -0.01) | -0.19% (-0.42 to +0.03) | +48.7% | +14.3% | +49.1% | +16.0% |
| Match of 6, from the start | -0.09% (-0.56 to +0.43) | -0.09% (-0.30 to +0.13) | +44.6% | +10.7% | +47.6% | +12.4% |
| Match of 3, once the text repeats | -0.16% (-0.47 to 0.00) | 0.00% | +47.5% | +13.9% | +54.5% | +17.2% |
| Match of 4, once the text repeats | -0.06% (-0.17 to 0.00) | 0.00% | +47.1% | +12.3% | +53.9% | +16.6% |
| Match of 3, once it repeats, counts carried between replies | -0.25% (-0.64 to +0.01) | 0.00% | +52.6% | +15.1% | +63.8% | +21.0% |

- **The switch leaves the sampled replies as they were.** At temperature 0 it changes one of the four replies, by 0.8%.
- **The chances of sampled replies help without the switch and hurt with it.** Splash's table loses 0.53% on the sampled replies from the start, and the shares counted by issue #121 lose 0.19%. On the made text with the switch and one change in 40, Splash's table gives +54.5% and those shares +48.0%.
- **Other settings tried.** An average of 3 or 6 tokens in place of 4, a weight of 1/8 or 1/2 for a trial in place of 1/4, and 8, 16 or no length of match that turns copies on by itself. On the recorded replies they differ by less than their intervals. Six tokens and the weight of 1/2 lose 1 to 4 points on the text with one change in 12.

The settings were chosen on these same texts.

## On the Mac mini

Measured on 25 December 2026 in the joined engine at 45ec8830, temperature 1, all pieces of the engine that won switched on. The arms took turns. Swap stood still. The times came before the [rule for steady measurements](../../benchmarks/steady.md): the clock was not recorded, so they are provisional.

| Request | Arm | Tokens per second, median | Range | Tokens a cycle |
| --- | --- | ---: | --- | ---: |
| An edit that repeats a long file, 4 visits, 632 to 748 tokens | No copies | 315.8 | 273.9 to 330.7 | 7.05 |
| | Match of 3, once the text repeats | **435.7** | 405.1 to 448.0 | 11.09 |
| | Match of 6, from the start | 390.7 | 357.3 to 442.9 | 9.51 |
| Four ordinary texts, 2 visits each, 511 tokens | No copies | 150.3 | 122.5 to 202.4 | 2.83 |
| | Match of 3, once the text repeats | 149.7 | 132.3 to 199.3 | 2.77 |

- **An edit comes 38% faster with a match of 3**, and every visit with it beats every visit without copies.
- **Ordinary replies show no difference.** Copies were guesses in 1 cycle of each reply to one of the four texts, and in none to the others. Two visits of the same arm differ by up to 46 tokens per second, so these runs could not show a small loss. The replay models none when sampling and 0.16% at temperature 0.
- **The match of 6 is not clearly apart** from the match of 3: two of its four replies were longer, and slower.
- **Decision.** A match of 3, once the text repeats, is on in the service.
- **Missing.** Edits at temperature 0, and other lengths than 16 tokens for the match that turns copies on by itself. Splash copies too, and no run has compared the two on such a request.

Two doubts of the review about the average that turns copies on:

- **A short copy that is wholly right would count against the text.** It cannot occur: a copy always has 15 tokens, because it goes on over its own tokens where the earlier run reaches the end of the text.
- **The way out is slow.** From an average near 15, copies stay guesses for five copies in a row that fail at once, unless the match has 16 tokens. The rows spent in those cycles have not been counted, so the weight of 1/4 and the 4 tokens rest on the replay alone.

## History

- 2026-12-24 · Opened with the index, the copied guesses and their tests. The enumeration confirms the odds of the text on small models. Two deliberate errors, a draft that keeps the copied token and a refusal that leaves it half of the odds, made it fail.
- 2026-12-24 · Copies wait until the text repeats, after the replay showed that they lose on ordinary replies from a match of 3.
- 2026-12-25 · Measured on the Mac mini. The match of 3 goes on in the service.

## Next step

In the comparison with Splash on requests that repeat, both at temperature 0 and when sampling: run 8, 16 and 32 tokens for the match that turns copies on by itself, keep the match of 6 from the start as an arm, and count the rows spent after a copy stopped being right.
