# QWEN4-30 · Is the memory plan of the first Qwen4 version livable?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, resident memory without inference, with the engine's own expert store · **Opened.** 2026-12-24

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
- **Residency.** Not answered. The first read of a new store takes 57 to 60 ms from commit to end, and the median of the later ones is 51 to 55 ms. But the tool allocated its output just before, which asks Metal to make every buffer resident, and did not time that. In the second try of 9,265 slots, 11.3 GB were decompressed between the end of the fill and the exit.
- **Load.** 0.19 to 0.45 s for the dense weights. Part of the file was in the system's cache each time, up to all of it, because reads that skip the cache still take pages that others left there. The slowest case with a known share read about 1.9 of 2.46 GB from the SSD in 0.41 s. A load wholly from the SSD is not measured.
- **Stage check.** `embedding` has no difference over 237,568 values. `embedding-zeros` fails, as it must.

### What could make swap grow

Read again from the logs of these runs, before the second turn on the Mac. The arms of 9,016 slots and of the full context hold the same bytes, so the cause is in how the memory arrives, in what the machine held before, or in chance: neither arm ran twice.

| Cause | What the logs say | The trial that tells | Fix |
| --- | --- | --- | --- |
| **A. The reads of the fill leave file pages behind.** The tool reads spans that do not start on a page, and such a read is not wholly uncached | For. A load that read 2,231 MiB from the SSD left 1,254 MB more of the file in the cache, and one of 1,985 MiB left 962 MB. A fill reads 15 GB in 3 s | `plain` against `pages`: the column `files` during the fill | Whole pages, which the engine's own store already reads (`src/expert_store/files.rs`) |
| **B. The store is compressed while it fills.** Its pages are written by the processor and not wired until the device uses them. They hardly compress, so the work frees nothing | For. The compressor held 10 to 11 GB at the end of both fills of 9,265 slots, and the other programs had 1.8 GB in all | `plain` against `step`: `own_compressed` and `wired` during the fill | The device writes or reads each part before the next is filled, which the engine's own store already does |
| **C. The file cache was full before the fill** | Open. 7.0 GB of the model were in the cache before the arm of 9,016 slots, the first large one of the day. 0.7 to 1.9 GB were there before the later ones | `warm` against `cold` for the same fill | Forget the model's pages before the fill |
| **D. Idle memory of other programs goes to swap once.** The first large arm pays for all | Open. The new swap stayed after the tool ended, so most of it belongs to others. The second try of 9,265 slots still swapped, but less: 132 MiB after 287 | The programs' compressed memory before and after each arm, and the order of the arms, reversed in the second round | None in the engine. A small growth that a repeat does not show is not a limit |
| **E. The speed of the fill** | Against. The arms that held were filled faster, at 6.1 to 6.2 GB/s, than those that failed, at 3.9 to 5.8. The slow fill is an effect | `--free`, only if the arms above all fail | Pace the readers by free memory |
| **F. The machine is full.** The other programs, wired memory of the system and the store do not fit | Against for 9,016 slots, whose bytes held at the full context. Open for 9,265 | `engine` fails in both rounds, with `own_compressed` at zero and few file pages | None. The cap is the limit beside these programs |
| **G. More than Metal keeps resident** | Not read before. The store of the full plan brings the buffers to 19.03 GB | `working set` in each log | A smaller store |

A and B have a consequence for the cap. The store that the engine uses since PR #102 reads whole pages and lets the device write every slot, so it fills in another way than the tool that set the cap. It has filled 8,866 slots at 6.7 GB/s with swap level (QWEN4-35). It has not filled more.

### Protocol of the second turn

[The script](../../modules/apple-m5-pro/qwen4/compute/examples/hold_memory/trial.sh) runs eight arms of ten seconds in one order and then in the other. Every arm first takes the model out of the file cache, and the `warm` ones then put 7 GB of it back. Every arm samples the fill ten times a second.

| Arm | Slots | Buffers | Fill |
| --- | ---: | ---: | --- |
| `plain-warm`, `plain-cold` | 9,349 | 19.03 GB | The present one of the tool |
| `pages-warm` | 9,349 | 19.03 GB | Whole pages, written by the processor |
| `step-warm` | 9,349 | 19.03 GB | The present reads, and the device reads each buffer before the next is allocated |
| `engine-warm`, `engine-cold` | 9,349 | 19.03 GB | The engine's own store |
| `empty-warm` | 9,114 | 18.63 GB | The present one, with the bytes of the arm that failed |
| `context-warm` | 8,265, beside 131,072 tokens | 18.63 GB | The present one, with the bytes of the arm that held |

9,349 slots are the plan of main with 100 MB for the process and no cap, and 8,500 are the same at the full context. 9,114 and 8,265 are its room with 500 MB.

An arm holds when swap is not above its start in any of its reads. The engine's fill replaces the evidence for the cap when it holds in both rounds. Then it is held for 600 seconds with 9,349 slots at an empty context and with 8,500 at the full one. If the second fails, 8,265 slots are held there. If the engine's fill fails in a round, the table above names the next arm, and the cap stays.

These holds read the store once a second. A store that rests for minutes between two requests is another question, because the system may then compress what nothing has used.

### Results of the second turn

The same Mac, 25 December 2026, commit `be08e3c`, 02:22 to 02:56 local time. Neither Splash nor `lwied` ran. The Claude app and a remote desktop host stayed open. Swap was 653 MiB before the first arm. Metal advises to keep at most 20.43 GB resident.

| Arm | Rounds | Swap growth | Own bytes compressed during the fill | Wired at its end | Wait of the first read for residency |
| --- | --- | ---: | ---: | ---: | ---: |
| `plain-warm` | Failed twice | 326 and 234 MB | 11.4 and 3.2 GB | 3.4 and 3.7 GB | 1.2 and 2.6 s |
| `pages-warm` | Failed twice | 583 and 329 MB | 11.6 and 12.2 GB | 3.4 and 4.1 GB | 1.5 and 1.5 s |
| `context-warm` | Failed twice | 224 and 170 MB | 11.6 and 12.3 GB | 3.2 and 3.3 GB | 1.8 and 1.4 s |
| `empty-warm` | Held twice | None | 630 and 18 MB | 2.9 and 2.9 GB | 0.2 and 0.1 s |
| `plain-cold` | Held twice | None | None | 3.4 and 3.4 GB | 0.1 and 0.1 s |
| `step-warm` | Held twice | None | 17 and 17 MB | 21.7 and 19.7 GB | None |
| `engine-warm` | Held twice | None | 17 and 17 MB | 21.8 and 21.8 GB | None |
| `engine-cold` | Held twice | None | 16 and 0 MB | 21.9 and 21.8 GB | None |

**The cause is B, and C decides when it shows.** Memory that the processor writes is not wired until a command of the device needs it. While the store filled, the system compressed up to 12 GB of it to make room, which freed almost nothing, because experts do not compress. The first command then waited 1.2 to 2.6 s for the whole store to become resident, and most of the swapping happened there. With an empty file cache the same fill found room and held. When the device writes or reads each part of the store as it fills, its pages are wired at once, and swap stays level with a full file cache too.

- **A is refuted.** Whole pages failed like the other reads, with as many file pages in memory.
- **The size is not the cause.** The full context with 8,265 slots held the bytes of the arm that had held before, and failed twice after a full file cache. The first turn did not control the cache.
- **D is the effect.** What went to swap belongs at least in part to other programs: the compressed memory of the Claude app rose in five of the six failures.
- **F and G are refuted at this size.** The engine's store leaves room for the other programs, and Metal's advice is above the 19.04 GB of all the buffers.
- **E was not run.** No arm needed it.

| Hold of the engine's store, 600 s | Slots | Buffers | Largest footprint | Swap at the start, highest and at the end | Median read |
| --- | ---: | ---: | ---: | --- | ---: |
| Empty context | 9,349 | 19.03 GB | 19,113,282,512 | 1,764, 1,764 and 1,588 MB | 56.8 ms |
| 131,072 tokens | 8,500 | 19.03 GB | 19,114,201,024 | 1,571, 1,571 and 1,512 MB | 51.6 ms |

Pressure stayed normal, and the system swapped nothing out during either hold. Between seconds 200 and 300 the tool's own compressed bytes rose from 13 to about 700 MB and stayed there. The read times did not change. The tool holds the parts of the plan beside the store without using them, which is the likely source.

**The process.** The footprint is 86 MB above the buffers of the plan, 14 MB of them the staging memory of the store. The tokenizer adds 11 MB (issue #93). The plan now gives the process 100 MB, and the cap on the slots is gone. The pipelines of the other stages are not in this figure. The plan of main gives 9,375 and 8,526 slots with the state that the engine measured since, for the bytes held here.

## Evidence

- Code: [the plan](../../modules/apple-m5-pro/qwen4/compute/src/memory.rs), [the dense weights](../../modules/apple-m5-pro/qwen4/compute/src/dense.rs) and [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs)
- Tests: [the plan](../../modules/apple-m5-pro/qwen4/compute/tests/memory.rs) and [the placement](../../modules/apple-m5-pro/qwen4/compute/tests/dense.rs)
- Raw output: `~/lwie-qwen4-base/.build` on the Mac mini
- Raw output of the second turn: `~/lwie-qwen4-base/.build/issue-108` on the Mac mini
- **Missing.** The footprint of the whole engine with its draft and prefix copies, a store that rests between two requests, and a load wholly from the SSD.

## History

- 2026-12-24 · Opened with the plan and its tests. No measurement yet.
- 2026-12-24 · Measured. The full context holds as planned. At an empty context the plan keeps to 8,866 slots, the most that held.
- 2026-12-24 · The causes listed against the logs, and the trial written. The claim on residency withdrawn, because the tool did not time the request.
- 2026-12-25 · Confirmed with the engine's store. The device has to write the store as it fills. The cap of 8,866 slots is lifted, and the process gets 100 MB in place of 500.

- 2026-12-29 · `speculate --rests` is written for [issue #159](https://github.com/ddonofrio/lwie/issues/159). It loads the draft and the tokenizer, prints the footprint less the other parts of the plan beside its 100 MB after the load, the replies and the rests, and times the first steps after 1, 60, 300 and 660 s without a command, and after 300 s without the requests for residency. The prediction stands in the issue: the process needs 124 to 126 MB or more. It has not run.

## Next step

Read the footprint and swap of the whole engine, with the draft, three prefix copies and a full context, in the runs of issue #95. Reopen this entry if the process takes more than its 100 MB, if swap grows, or if a request after minutes of rest finds its store compressed.
