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

The dense tensors of the file take 2,463,085,056 bytes. The design used 2,445,492,224, which is Splash's figure for its own form of them. The buffers of the output head and of the choice of attention blocks had no line in the design. With these the plan has room for 9,011 and 8,162 slots.

### Results

Mac mini with M5 Pro and 24 GiB, macOS 27.2.1, 24 December 2026, commit `131346d`. Neither Splash nor `lwied` ran. Other programs of the desktop stayed open and had 1.16 GB in swap before the first run. An arm fails when swap is higher than at its start.

| Keys and values | Slots | Result | Largest footprint | Swap at the start, then highest during the hold |
| --- | ---: | --- | ---: | --- |
| none | 9,016 | Failed at second 0 | 18,690,864,808 | 1,204,748,288, then 1,496,645,632 |
| none | 8,716 | Held 600 s | 18,179,487,088 | 1,387,593,728, then level or lower |
| none | 8,866 | Held 600 s | 18,435,241,496 | 1,345,650,688, then level or lower |
| 131,072 tokens | 8,167 | Held 600 s | 18,691,307,200 | 1,286,930,432, then level or lower |
| none | 9,265 | Failed at second 0 | 19,115,472,912 | 1,135,869,952, then 1,436,352,512 |
| none | 9,265, repeated | Failed at second 0 | 19,115,259,896 | 1,377,632,256, then 1,516,437,504 |

- **The fixed part.** The footprint is the sum of the buffers plus 6 MB after the load, 14 MB with the store and 64 MB once the device has read it. The prediction of less than 0.50 GB holds for the base. Later tickets add pipelines, the tokenizer and staging.
- **Swap.** The arm of 9,016 slots and the full context of 8,167 hold the same bytes, 18.627 GB, yet the first failed and the second passed. The size alone does not decide. The failures come within seconds of the fill. At the end of the fill of 9,265 slots the system had 10 to 11 GB in its compressor, few free pages and a pressure of 2. After the first read of the device the pressure was 1 again. The buffers of the tool must be most of that, because the other programs had about 1.8 GB of such memory. The holds that passed were sampled only after that read, so they can have had the same peak.
- **Whose memory was swapped.** Not measured. The new swap stayed after the tool ended, which points to other programs.
- **Residency.** The first read of a new store takes 57 to 60 ms from commit to end, and the median of the later ones is 51 to 55 ms. A store that has to become resident first would show there, and at most 7 ms do.
- **Load.** 0.19 to 0.45 s for the dense weights. Part of the file was in the system's cache each time, up to all of it, because reads that skip the cache still take pages that others left there. The slowest case with a known share read about 1.9 of 2.46 GB from the SSD in 0.41 s. A load wholly from the SSD is not measured.
- **Stage check.** `embedding` has no difference over 237,568 values. `embedding-zeros` fails, as it must.

## Evidence

- Code: [the plan](../../modules/apple-m5-pro/qwen4/compute/src/memory.rs), [the dense weights](../../modules/apple-m5-pro/qwen4/compute/src/dense.rs) and [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs)
- Tests: [the plan](../../modules/apple-m5-pro/qwen4/compute/tests/memory.rs) and [the placement](../../modules/apple-m5-pro/qwen4/compute/tests/dense.rs)
- Raw output: `~/lwie-qwen4-base/.build` on the Mac mini
- **Missing.** The owner of the swapped memory, a load wholly from the SSD, and a hold of more than 8,866 slots.

## History

- 2026-12-24 · Opened with the plan and its tests. No measurement yet.
- 2026-12-24 · Measured. The full context holds as planned. At an empty context the plan keeps to 8,866 slots, the most that held.

## Next step

[Issue #108](https://github.com/ddonofrio/lwie/issues/108) holds this work. Find what the fill does to memory before a larger store is tried: fill it in steps that the device reads one by one, so that each part is in use before the next is written, against the present fill. [The hold](../../modules/apple-m5-pro/qwen4/compute/examples/hold_memory/main.rs) does it with `--step`, and prints pressure and swap ten times a second during the fill. Run `vm_stat 1` beside it for the compressor. If steps keep swap level, hold 9,246 slots at an empty context and 8,397 at the full one, which is the plan with 100 MB for the process. Otherwise the present limit stands.
