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
- **Missing.** Every run on a device.

## History

- 2026-12-24 · Opened with the record, the program and the reader.
- 2026-12-24 · In the emulation of Metal on Linux, on the small made model, the record is whole, and the passes run again give one set of scores whole, repeated and part by part, for each number of rows. The kernels that wait for the host cannot run there. The loop's own test fails there without this change too: passes of several rows do not have the bits of plain steps after a reply. The cause is the order in which the recurrent step sums the rows of a tree, and since `6a43797` that test allows for it. This run was without that comparison.
- 2026-12-24 · Peer review of the code. Lost cycles count apart, the replay counts only the time with a command, and the passes that missed nothing are the control of the wait.

## Next step

Run the commands once the loop has passed its checks on the Mac mini, about 12 minutes by estimate.
