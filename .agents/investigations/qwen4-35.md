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

**Second protocol, written before its run.** The first one gave each arm other experts, and some experts were already in memory, so its arms cannot be compared. Now `reads` gives every arm the same experts in each round, in an order drawn anew. It drops the rounds in which any arm got an expert in less than 0.1 ms, which no SSD of this Mac can do. The arms are 4, 8 and 16 threads with pieces of 304, 512 and 1,024 KiB, and the control twice. A span has 34 to 37 pages of 16 KiB, so 1,024 KiB reads it whole, 304 KiB in two halves, and 512 KiB in a large part and a small one. Four processes with their own seeds run 1,000 rounds each. An arm becomes the default if the 95% interval of its paired difference lies below zero at 1 and at 2 experts in all four processes, and in none of them lies above zero at 4 or 8. Of several such arms the fastest at 1 and 2 wins, and of two that cannot be told apart, the one with fewer threads. The prediction is that whole spans win by 0.02 to 0.05 ms at one expert, because the small part of a span costs a request of its own.

The device is idle before each request, so its clock may be lower than in a pass. [Issue #84](https://github.com/ddonofrio/lwie/issues/84) measures the wait inside a pass.

## Evidence

- Code: [the store](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/mod.rs) and [the program that times it](../../modules/apple-m5-pro/qwen4/compute/examples/expert_store/main.rs)
- Tests: [the account and the reads](../../modules/apple-m5-pro/qwen4/compute/tests/expert_store.rs) and [the device part](../../modules/apple-m5-pro/qwen4/compute/tests/expert_slots.rs)
- Guide: [the expert store](../../modules/apple-m5-pro/qwen4/expert-store.md)
- Commit measured: `da2af73`, on the Mac mini with macOS 27.2.1 and 47 GiB of free disk. Swap in use stayed at 1,206 MB. The raw output is on the maintainer's Mac in `~/lwie-expert-store-results`
- **Missing.** The run of the second protocol.

The stage check finds no wrong byte in any of the 40 blocks of the real model. The device tests pass, also under the validation layer of Metal, which reports nothing.

**First fill.** 8,866 experts, 15.1 GB, in 2.24 and 2.28 s, which is 6.75 and 6.64 GB/s. The device converts 32 experts in a command beside the reads at 0.022 to 0.023 ms an expert. The process then holds 69 MB more than the bytes of the slots, 14 of them the staging memory.

**Loads.** Medians in ms from the request to the table, with the control's 8 threads and 512 KiB. Two processes of 24 rounds, with the control twice in each, give these ranges. Some of the experts were already in memory, so the SSD alone is a little slower.

| Missing | Total | Read | Conversion on the device | The rest |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.61 to 0.64 | 0.43 to 0.46 | 0.014 to 0.015 | 0.16 to 0.17 |
| 2 | 0.88 to 0.92 | 0.69 to 0.72 | 0.025 to 0.031 | 0.16 to 0.17 |
| 4 | 1.45 to 1.52 | 1.21 to 1.30 | 0.055 to 0.066 | 0.16 to 0.17 |
| 8 | 2.84 to 3.11 | 2.22 to 2.39 | 0.130 to 0.140 | 0.52 to 0.55 |

What a load takes beside the read and the conversion jumps from 0.16 to about 0.55 ms in most loads of 8. The same happens in some of 4. The device may go to sleep during a read of about 2 ms. That is not checked, and a device that waits inside a pass would not show it.

**Reads of recorded routes.** The store reads exactly what the offline replay counts. Each pair of replies runs after the other pair, which is not counted. The rows are all accepted, so real passes read more.

| Counted replies | Slots | Experts read per token, passes of 1 row | Of 4 rows |
| --- | ---: | ---: | ---: |
| code-2 and prose-2 | 6,614 | 3.118 | 3.118 |
| | 8,866 | 0.444 | 0.444 |
| code-1 and prose-1 | 6,614 | 1.573 | 1.575 |
| | 8,866 | 0.239 | 0.239 |

## History

- 2026-12-24 · Opened with the store and its tests. No measurement yet.
- 2026-12-24 · Measured on the Mac mini. The bytes, the account and the prediction of the first fill hold, and the conversion at 8 stays under 0.15 ms. The comparison of the arms is void: they read other experts, some of them from memory. A second protocol replaces it.

## Next step

Run the second protocol on the Mac mini, four times about one minute: `expert_store reads MODEL --rounds 1000 --seed 1` to `4`.
