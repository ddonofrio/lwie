# QWEN4-35 · How long does a missing Qwen4 expert take from the SSD to its slot?

**Status.** Open · **Stage.** Prototype · **Scope.** Routed experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, the store alone · **Opened.** 2026-12-24

## Reason

[Issue #83](https://github.com/ddonofrio/lwie/issues/83) builds the expert store from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). A pass waits while a missing expert is read, so that time decides how much a larger store gains.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A missing expert costs a Splash cycle about 0.2 ms ([issue #44](https://github.com/ddonofrio/lwie/issues/44)). Converting 14 experts to `tiles` takes 0.18 ms on the device ([QWEN4-22](qwen4-22.md)) |
| Mechanism | An expert of 1,703,936 bytes is divided into pieces that several threads read at once, in whole pages and without the file cache. One command converts all the experts of a turn. Competing explanation: the way to the device and back, 106 to 170 µs by Splash's measurement, weighs as much as the read |
| Prediction | More pieces at once shorten one missing expert and change little at 8, where the SSD is already full. The conversion on the device takes less than 0.15 ms at 8. The first fill reads at 5 GB/s or more |
| Limit of the gain | A code cycle of Splash misses 14 to 26 experts. Each 0.05 ms less for one is at most 0.7 to 1.3 ms in such a cycle |
| Control | 8 threads beside the caller and pieces of 512 KiB, the size that Splash reads (`runtime/model/ExpertStore.cpp:44` at `4250b866`) |
| Inputs | The first file of the model. Random blocks and random absent experts, 1, 2, 4 and 8 at a time |
| Invariants | Each slot holds the bytes of the scalar arrangement. The account reads as many experts as the offline replay |
| Falsifier | No arm is faster than the control by five times the noise. Then the control stays |
| Measurement | Host time from the request to the table, with the read, the conversion on the device and the rest apart. Arms of 4, 8 and 16 threads and pieces of 128, 256, 512 and 1,024 KiB, in mirrored order, 24 rounds. The control runs again as its own arm for the noise |
| Decision | The arm with the lowest time for 1 and 2 missing experts, the usual case, becomes the default if it loses nothing at 4 and 8 |

The device is idle before each request, so its clock may be lower than in a pass. [Issue #84](https://github.com/ddonofrio/lwie/issues/84) measures the wait inside a pass.

## Evidence

- Code: [the store](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/mod.rs) and [the program that times it](../../modules/apple-m5-pro/qwen4/compute/examples/expert_store/main.rs)
- Tests: [the account and the reads](../../modules/apple-m5-pro/qwen4/compute/tests/expert_store.rs) and [the device part](../../modules/apple-m5-pro/qwen4/compute/tests/expert_slots.rs)
- Guide: [the expert store](../../modules/apple-m5-pro/qwen4/expert-store.md)
- **Missing.** Every measurement on the Mac mini.

## History

- 2026-12-24 · Opened with the store and its tests. No measurement yet.

## Next step

Time the arms and the first fill, and replay the recorded routes of [QWEN4-15](qwen4-15.md), on the Mac mini.
