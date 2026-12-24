# QWEN4-53 · Do guesses copied from the request's own text make generation faster?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, the host's part of the speculation loop · **Opened.** 2026-12-24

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
- **Missing.** The replay of issue #121, every run on a device and the text that repeats a file.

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

## History

- 2026-12-24 · Opened with the index, the copied guesses and their tests. The enumeration confirms the odds of the text on small models. Two deliberate errors, a draft that keeps the copied token and a refusal that leaves it half of the odds, made it fail.

## Next step

Run the arms over the records of issue #121, choose the shortest match, then ask for a turn on the Mac mini.
