# QWEN4-96 · Which of the forms that are still off make a Qwen4 reply faster?

**Status.** Open · **Stage.** Built and off, no timing · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows, up to 129,000 tokens · **Opened.** 2026-12-28

## Reason

Several forms were written beside the first version and never timed under [the steady testbed](../../benchmarks/steady.md). At 100,000 and 129,000 tokens the ranges of LWIE's and Splash's rates still overlap, so forms for long contexts come first.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 97,000 tokens the scores of the token blocks cost 0.6 ms of a pass of one row and 1.7 of one of 8 (#258). PR 253 chooses the same blocks in a prompt with fewer reads |
| Mechanism | The sifted kernels score every block with one byte a value and only the near ones exactly. The other forms do the same work in less code or with fewer reads |
| Prediction | See the table |
| Control | The present form, in the same process and in mirrored order |
| Inputs | One long text at 8,000 to 129,000 tokens, three texts of about 2,000 tokens |
| Invariants | The same bits, except for the wide tiles, which round in another way. Every way to score blocks chooses the same ones |
| Falsifier | The gain is not above the difference of two equal arms, or one number of rows loses |
| Measurement | Time of whole passes, missing experts, footprint, swap |
| Decision | A form that wins goes on, for the lengths and numbers of rows where it wins |

| Form | Acts at | Expected gain, *not measured* |
| --- | --- | --- |
| `Scoring::Sifted` in the passes of a reply (#258), also with products of 4 rows in place of 8 | Long contexts, perhaps from 24,000 tokens | 1.5% to 3.5% of a pass at 97,000 to 129,000 tokens |
| `Options::prime` with a cold store | The first steps after a prompt | Up to 1% of a reply |
| `Recurrent::short` | Every pass | At most 0.1 ms, 0.6% |
| `expert_step::Options::wide_tiles` | 9 to 16 rows | 0.5 to 1 ms of 24. Such passes are 1% to 6% of the cycles, 18% in replies that copy text |
| Near scores for 6 rows only past 48,000 tokens | 6 and 7 rows at 24,000 to 48,000 tokens | 0.2 ms of 22 |

## Evidence

- Code: [the choice of blocks](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice_sift.metal), [the recurrent step](../../modules/apple-m5-pro/qwen4/compute/src/recurrent.metal), [the expert pass](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal). Programs: `long_context --scorings`, `plain_step prime --cold`, `verify_pass undecided`
- **Left out.** Kernels for 3, 5, 6 and 12 rows (#139): with the present products a third row costs 1.1 ms, no more than its neighbors, and those kernels act on at most 0.05 ms. Reading experts ahead (#107): at most 8 ms in a whole reply with the saved uses, and 13 to 22 wrong reads for each right one in long contexts. A mix that norms first (#130): it lost in whole passes. A kernel inside the product that feeds it (#162): no form of it is written
- **Beside this entry.** The image model's empty room lent to the experts needs only the settings `image_reserve` and `short_saving`. It was timed with the smaller store of #190, in two processes: 1.5% more tokens a second at 100,030 tokens of code and 1.2% at 110,167 of prose, level up to 32,033. The peak rose from 19.25 to 19.86 and 19.99 GB, and one process reached 20.042, over the ceiling of 20.03. So it stays off. The table is in the report of [the memory study](https://github.com/ddonofrio/lwie/blob/claude/project-thread-70h42t/benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length)
- **Missing.** Every time

## History

- 2026-12-28 · Opened. The forms are on main, off.

## Next step

One run on the Mac mini, about 11 minutes.
