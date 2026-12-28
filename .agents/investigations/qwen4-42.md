# QWEN4-42 · Does the speculation loop generate faster than Splash with the text the target would give?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one sequence, sampled and greedy · **Opened.** 2026-12-24

## Reason

[Issue #90](https://github.com/ddonofrio/lwie/issues/90) joins the draft and the verify pass, from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). It gives the first generation rate to set beside Splash's.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's cycle takes 18.10 + 0.86·R ms for R rows and gives 2.08 to 2.76 tokens (PR #72 and PR #74). The best tree of 16 rows gives 3.00 tokens per pass with incoai's draft when sampling (PR #75) |
| Mechanism | A row is checked when its chance of a token is worth its time. Every child drawn is tested, so the choice of rows changes the speed and not the odds of the text. Competing explanation for a slow result: the chances or the line are wrong, and rows are bought that do not pay |
| Prediction | The emitted tokens follow the target's odds exactly for every choice of rows that the loop makes. At temperature 0 and with one arithmetic for every number of rows (`registers`), the tokens equal those of plain steps. With the engine's own mix some differ, because passes of three rows or more round their rows to BF16, and the replay over the reference texts passes the fidelity gate of `fidelity.py compare --own`. The rate passes Splash's 101.7 to 113.1 tokens/s on the four prompts of issue #42 |
| Limit of the gain | Tokens per pass cannot exceed one more than the levels of the draft, eight |
| Control | Splash in alternating runs, and plain steps with the same expert store |
| Inputs | The four prompts of issue #42, 1,024 tokens, launch sampling and temperature 0 |
| Invariants | A row never depends on the draws of its own children. No random number serves two choices. A seed repeats a reply |
| Falsifier | An enumeration where a text's odds differ from the target's, or a rate below Splash's |
| Measurement | Tokens per second, time, tokens and rows per cycle, missing experts and time without GPU work, then the five ABBA comparisons of issue #90 |
| Decision | Each shape, cut and store size takes the arm that wins. The loop is on by default if it beats plain steps |

## Evidence

- Code: [the host's part](../../modules/apple-m5-pro/qwen4/compute/src/speculation.rs)
- Tests: [every draw of small models](../../modules/apple-m5-pro/qwen4/compute/tests/speculation.rs)
- Device: [the join with the engine and the draft](../../modules/apple-m5-pro/qwen4/compute/src/speculation/device.rs), [its test](../../modules/apple-m5-pro/qwen4/compute/tests/speculation_device.rs) and [the program that measures](../../modules/apple-m5-pro/qwen4/compute/examples/speculate/main.rs)
- [The note on the loop](../../modules/apple-m5-pro/qwen4/speculation.md)
- [The report](../../benchmarks/results/qwen4-speculation/README.md) with every reply of the comparison
- **Missing.** The same comparison on main and with one client for both engines, which is issue #95.

## History

- 2026-12-24 · Opened with the tree, the choice of rows, the acceptance and their tests. The enumeration confirms the odds of the text on small models. It also shows that the rule in issue #90 is too wide: a row chosen by the draws of its own children changes the text by more than 1e-3.
- 2026-12-24 · Added the cycle that joins the draft and the pass, tested with small models in place of the device.
- 2026-12-24 · Joined the cycle to the verify pass and the draft. It is type-checked for Apple silicon and has not run. Reading the two showed that the draft read the output head in the order of the file, after the engine had arranged it for the dense products. The draft now reads the arranged order.
- 2026-12-24 · Issue #121 replayed recorded texts and found that the loop judged sampled guesses as if the temperature were 0: first children stayed more often than expected and later ones less often. The chance of a sampled guess now goes by its place. The model gives 5.3% less time per token (4.6% to 6.3% on each of four texts). The Mac decides: `1x4z` keeps the old form.
- 2026-12-24 · The device test ran in the Linux emulator and showed that passes of several rows do not have the bits of plain steps even with `--registers`. Without the products of the recurrent state, every captured row of passes of 1 to 9 rows had equal bits, so the order of the sums in that step is the only cause. After the first block the error is about 2e-7 of the largest value, and it grew to 1e-3 to 8e-3 at some tokens, where it can swap two experts. The strict check now allows for that, with a control. The test passes in the emulator.
- 2026-12-24 · Took the [profile of the cycle](../../modules/apple-m5-pro/qwen4/cycle-profile.md) of issue #128 into the loop. An arm without `p` runs without it. The device test passes in the emulator with it, with the final expert step and with the attention of several rows in the matrix units.

- 2026-12-24 · First run on the Mac mini, at b67ee5a5, with 8,866 slots, 18.54 GB at most and swap flat. Launch sampling, 1,024 tokens, two visits a prompt in ABBA: `1x4` gives 128.2, 139.0, 104.8 and 116.1 tokens/s on code, code-new, prose and prose-new, and `1x4r` 136.0, 146.6, 106.1 and 112.8. Splash's 112.2, 113.1, 101.7 and 104.3 are from another session, so this is no comparison yet. Median cycles take 15.2, 17.3, 19.8, 21.2 and 25.5 ms for 1, 2, 3, 4 and 8 rows.
- 2026-12-24 · Strict check on the same commit: 124 of 4,092 tokens differ from plain steps, and 99 of the control. The limit fixed before the run, twice the largest shift, came out at 7.7 to 13.0 and none passes it. It is so wide that it proves nothing. What speaks for the loop: the first token of a pass differs in 44 of 1,490 cases (3.0%) and the later ones in 80 of 2,602 (3.1%), so the rows of a tree add no error of their own. Half of the gaps are below 0.26 and five of them above 2. The control now records its gaps too, and the next run compares the two.
- 2026-12-24 · The device test failed first on the Mac and passes at 08d10a2c. It counted right guesses over the whole reply, and the reply of the small model left the text of the plain steps after 49 of 59 tokens, at two tokens that are nearly tied.
- 2026-12-25 · With the faster mixes of issue #80 (PR 145), a one-row reply of the small model leaves the plain steps in the Linux emulator: the best token leads the reply's by 0.59, over the test's limit of 0.1. The cause is rounding. The scalar reference, given the engine's experts, finds the kept rows within 0.8% (root mean square), and the engine's experts are exactly the best of its own scores. Two choices of 236 differ from the reference's, both between nearly tied experts. The device test now compares with that reference, at the limit of the verify pass's test, in place of the plain steps' scores. It passes in the emulator. It has yet to run on the Mac.
- 2026-12-25 · Confirmed at `beedbd15`, which joins every open piece of the engine. In six alternating processes LWIE gives 160.6, 172.5, 132.7 and 144.5 tokens/s on code, code-new, prose and prose-new, and Splash 108.8, 114.8, 99.9 and 105.1 (medians of 12 replies). The same passes agree with Splash's reference in 96.09% of first choices and 96.26% of the odds. The highest footprint is 19.20 GB, with swap flat.
- 2026-12-25 · Strict check: 126 of 4,092 tokens differ from plain steps and 145 of the control, with gaps of the same size. So nothing beyond rounding shows. A seed gives equal replies in two processes. The device test in its earlier form passes on the Mac at the same commit.
- 2026-12-25 · Up to four children, up to two, two cuts of the odds, a fixed first rate, the draft's own odds and Splash's ranges ran beside the default. One child loses 2% to 8%, both cuts are slower, and the rest is within the spread of the replies. With 6,614 slots the loop reads 4 to 26 experts a cycle and loses 7% to 25%.
- 2026-12-25 · The recorded size of a pass costs little: with equal rows, cycles whose limit was 16 rows take 0.01 to 0.09 ms more than those with 8, and 0.30 at eight rows. A pass runs the rows of its tree, not those of its size.
- 2026-12-25 · `Costs::MEASURED` takes whole cycles in place of passes alone: the eighth row costs 1.2 ms in a cycle and 0.6 in a pass alone. The replay of issue #121 models 0.58% more speed when sampling (0.40% to 0.74%) and 1.34% at temperature 0 (0.5% to 2.3%). Cycles with more rows also differ in their text, so part of a step may not come from its row.
- 2026-12-26 · Prices by the length of the text (issue #189) ran beside the default on the steady testbed, at 4,000, 32,000 and 97,000 tokens and at 1,000 with 6,614 slots. No gain shows: 0.991 of the default's speed at 97,000 tokens (0.955 to 1.028). With every expert in memory a further row takes 1.12 ms at 1,000 tokens and 0.36 more at 97,000. The loop [keeps one table](../../benchmarks/results/qwen4-speculation/README.md#a-price-by-the-length-of-the-text).

## Plan of the runs, fixed before the first

All runs use the prompts of issue #42 (49, 38, 42 and 43 tokens), 1,024 tokens, the stop tokens 248044 and 248046, and no read-ahead.

1. `speculation_device`, then the four prompts at temperature 0 with `--check`, twice. The dense products use f32 for one or two rows and BF16 from three, so two tokens that are nearly tied can change places without an error in the loop. The first run therefore forces registers for every number of rows (`--registers`). The recurrent step still sums the rows of a tree in another order, which moves the last bits. So a different token there is an error to find before anything is timed if its score in the plain step is further from the best one than twice the largest shift of a score in the control (plain steps that write the state after every token). The second uses the engine's own mix and reports how many tokens differ, with both scores.
2. The same seed twice with an `r` arm. The replies are equal.
3. Launch sampling, visits in ABBA: `1x4`, `1x2`, `1x1`, `0.95x4`, `0.9x4`, `1x4r`, `1x4z` and `1x4x8` in one process, then processes with the plan's slots, 6,614, and 587 fewer than the plan's. `--image-reserve 0` joins them only if the plan stops below its limit of 8,866 slots, the most that held on the Mac mini, because otherwise the store does not grow.
4. Fidelity over the real mix. The passes that the code and prose visits recorded are replayed over the reference texts of issue #43 with `plain_step score --passes`, and `fidelity.py compare --own` has to pass. The report has the plain figures and the share of positions at each size of pass.
5. Each pass has its rows and the time of its cycle, so the time of a cycle by size goes to the replay of issue #121, which chooses the rows again with it. A floor fixed at 0.3 (`--row 1 --rate 0.3` with `1x4r`) runs once, because the replay puts it 0.3% to 1.0% ahead.
6. `Costs` already has the table of the verify pass. By the replay (64 repeats, modeled), it gives 1.2% more speed than the line when sampling (0.6% to 1.8%) and 1.9% at temperature 0 (0.5% to 3.3%). A limit of 8 rows changes nothing with it. One run with `--row 0.86` checks the gain on the Mac. By the same replay (128 repeats, modeled), a rate that stays at 0.11 takes 0.5% and 0.4% less time per token than the learned one when sampling, without and with misses, and 0.9% less and 0.2% more at temperature 0. The learned rate settles near 0.123 and 0.137, above the best one, so the loop now uses 0.9 of it. `1x4r` may still beat `1x4`. If it does on the Mac, every request keeps the first rate. After the first runs, `Costs` takes the rate that is best on the Mac, and `1x4r` runs again beside `1x4`. If the fixed floor still loses speed, look for better start values, by the kind of text or by the size of the pass. They cannot come from earlier requests, because a seed has to repeat a reply in a fresh process too. Last comes `1x4s` beside `1x4`, for the flatter odds of the draft (issue #140, modeled 0.8%). The runs may not tell so small a gain from chance.
7. Splash through its client, in processes that alternate with LWIE's. LWIE has no server in this branch, so its rate comes from the program, with the same definition: tokens after the first over the time after the first. The comparison with one client for both is that of issue #95.

The record gives tokens and rows per cycle for one, two and four children side by side.

An arm wins when it is faster on the median of the four prompts and slower on none beyond the noise. If the winner changes with the kind of text, look for a rule that switches it.

## Next step

Issue #95 repeats the comparison on main, through the service and with one client. The arms `1x4x8`, `1x4z`, `--row 0.86` and the floor fixed at 0.3 of the plan did not run: their modeled effects are below what four replies can tell. The profile of a cycle ([QWEN4-66](qwen4-66.md)) shows what is left to win.
