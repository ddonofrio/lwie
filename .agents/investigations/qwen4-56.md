# QWEN4-56 · Where does a decode cycle of LWIE spend its time on Qwen4?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one sequence, 1 to 16 rows · **Opened.** 2026-12-24

## Reason

[Issue #128](https://github.com/ddonofrio/lwie/issues/128) asks for the profile of LWIE's own cycle, in the categories of [QWEN4-12](qwen4-12.md) for Splash. The pieces were timed alone. Only a profile of the joined engine says which one to work on next.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's launch cycle takes 20.5 to 25.7 ms, of which the GPU has no work for 7% to 22% ([profile](../../modules/apple-m5-pro/qwen4/splash-profile.md)). The design in issue #54 estimates about 19.5 ms for LWIE from isolated kernels |
| Mechanism | A record of the loop itself gives the time without a command and its reasons. Running the recorded passes again with their experts in memory gives what a miss costs, and with each part alone the stages |
| Prediction | The two command handoffs of a cycle take 0.25 to 0.4 ms together (issue #123). The wait for experts falls below Splash's 1.5 to 5.7 ms, because the store is larger. The experts stay the largest stage from two rows on |
| Competing explanation | A stage alone can cost more than inside a pass, as Splash's expert passes do, and the pass repeated at once can find warmer caches than the first. So the stages rank and do not add up |
| Control | The same arm without the profile, in the order ABBA, and two equal runs of every pass |
| Inputs | The four prompts of issue #42, 1,024 tokens, launch sampling |
| Invariants | A profile changes no command, kernel or token. Every way to run a pass gives the same scores |
| Falsifier | A median cycle with the record that differs from the one without it by more than the noise |
| Measurement | Medians and means after 64 cycles, 128 cycles run again for each reply |
| Decision | The largest opening against Splash names the next work of issue #54 |

## Evidence

- [The method and its commands](../../modules/apple-m5-pro/qwen4/cycle-profile.md)
- Code: [the record](../../modules/apple-m5-pro/qwen4/compute/src/speculation/record.rs), [the passes run again](../../modules/apple-m5-pro/qwen4/compute/examples/speculate/profile.rs) and [the reader](../../scripts/cycle_profile.py)
- Tests: [the reader](../../scripts/test_cycle_profile.py), [the record](../../modules/apple-m5-pro/qwen4/compute/tests/speculation.rs) and [the loop with both on a small model](../../modules/apple-m5-pro/qwen4/compute/tests/speculation_device.rs)
- Raw output on the Mac mini, in `~/lwie-head-results`: `turn2-launch.jsonl`, `turn2-rows.jsonl` and `turn2-profile.txt`
- **Missing.** Contexts past 2,051 tokens, and a run beside Splash in one session.

## Result

At 08d10a2 on the Mac mini. [The figures](../../modules/apple-m5-pro/qwen4/cycle-profile.md#figures) have both tables.

- **The way of a command holds its prediction.** Its start and end take 0.28 to 0.30 ms of a cycle. All the gaps between commands take 0.57 to 0.58.
- **The wait for experts holds too.** 0.22 to 0.60 ms, against Splash's 1.5 to 5.7.
- **The experts are not the largest stage from two rows on.** The dense products with the mixes are, up to 4 rows. The experts pass them at 8.
- **The falsifier did not occur.** The mean cycles with and without the record differ by at most 0.47 ms, and equal visits by up to 0.80. The program prints means, so this is not the median that the rule names.
- **Largest opening against Splash.** The dense products and mixes, 1.10 ms at 8 rows, from sums of parts alone in two sessions.

## History

- 2026-12-24 · Opened with the record, the program and the reader.
- 2026-12-24 · In the emulation of Metal on Linux, on the small made model, the record is whole, and the passes run again give one set of scores whole, repeated and part by part, for each number of rows. The kernels that wait for the host cannot run there. The loop's own test fails there without this change too: passes of several rows do not have the bits of plain steps after a reply. The cause is the order in which the recurrent step sums the rows of a tree, and since `6a43797` that test allows for it. This run was without that comparison.
- 2026-12-24 · Peer review of the code. Lost cycles count apart, the replay counts only the time with a command, and the passes that missed nothing are the control of the wait.

- 2026-12-24 · First run on the Mac mini, 9 minutes.

## Next step

Issues #120, #130 and #139 work on the rows. Run the profile again when they are in the loop, and in one session with Splash's.
