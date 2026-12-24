# QWEN4-30 · Is the memory plan of the first Qwen4 version livable?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, resident memory without inference · **Opened.** 2026-12-24

## Reason

[Issue #78](https://github.com/ddonofrio/lwie/issues/78) builds the engine base from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). The design gives the expert store what a ceiling of 20.03 GB leaves, and 0.50 GB of the plan is a placeholder for the process.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash holds 6,614 experts with this launch, and its processes reach 18.11 GB at a short context and 19.03 GB at 100,000 tokens (issue #42). The design plans 9,034 slots at a short context and 8,185 at 131,072 tokens |
| Mechanism | The footprint of the process is the sum of its device buffers and a fixed part. Competing explanation: the system counts or compresses shared device memory in another way, and swap grows below the ceiling |
| Prediction | The fixed part takes less than the 0.50 GB of the plan. The full plan holds for ten minutes under 19.13 GB with swap flat |
| Limit of the gain | Each 0.1 GB of the fixed part that is not needed is 59 more slots |
| Control | The sum of the buffer lengths, and the counters of the system before the load |
| Inputs | The two files of the model. Expert bytes from the first file fill the store |
| Invariants | No inference runs, so no output can change |
| Falsifier | Swap grows, or the footprint passes 19.13 GB, with the planned slots |
| Measurement | Footprint, memory pressure and swap every second for ten minutes, at a short context and with keys and values for 131,072 tokens. The device reads the store during the hold, as inference would. The first read against the later ones tells whether a new store is resident before its first command |
| Decision | If an arm fails, the store shrinks until neither happens, and the plan takes the slots that fit |

The dense tensors of the file take 2,463,085,056 bytes. The design used 2,445,492,224, which is Splash's figure for its own form of them. With the size of the file and Splash's 406,208,512 bytes for the draft and 16,389,120 bytes for the output head, which the design left out, the plan gives 9,016 and 8,167 slots.

## Evidence

- Code: [the plan](../../modules/apple-m5-pro/qwen4/compute/src/memory.rs), [the dense weights](../../modules/apple-m5-pro/qwen4/compute/src/dense.rs) and [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs)
- Tests: [the plan](../../modules/apple-m5-pro/qwen4/compute/tests/memory.rs) and [the placement](../../modules/apple-m5-pro/qwen4/compute/tests/dense.rs)
- **Missing.** Every measurement on the Mac mini.

## History

- 2026-12-24 · Opened with the plan and its tests. No measurement yet.

## Next step

Measure the load, the fixed part and both holds on the Mac mini.
