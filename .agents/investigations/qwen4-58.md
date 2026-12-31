# QWEN4-58 · Does the residency set on the queue delay every command?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Commands of a plain step of Qwen4-35B-A3B on Apple M5 Pro · **Opened.** 2026-12-24

## Reason

[Issue #136](https://github.com/ddonofrio/lwie/issues/136). A plain step in which the host serves every block took 35 to 38 ms, against 12.8 without the host ([QWEN4-39](qwen4-39.md)). The device had no command for 22 to 25 of them.

## Explanation

| Field | Record |
| --- | --- |
| Observation | About 0.57 ms without a command for each of 40 blocks. The dispatches themselves are not slower. The expert step alone lost about 0.15 ms a block ([QWEN4-36](qwen4-36.md)) |
| Mechanism | LWIE puts the residency set of all its buffers, about 17 GB, on the command queue. Splash keeps its set off the queue, because Metal makes such a set resident before every command starts, and reports a wait that grows with its bytes (`docs/internals.md:2637-2655` and `2674-2677` at `4250b866`) |
| Competing explanation | The wake-up of an idle device, which Splash avoids with a kernel that spins (`docs/internals.md:2611-2622`), or a late notice of the event to the host |
| Prediction | Without the set on the queue the step with the host takes 17 to 20 ms: 12.8 and a handoff of 0.11 to 0.17 ms for each block. The usual step gains up to 0.3 ms at its start |
| Control | The set on the queue, twice in each round |
| Inputs | 100 steps after 850 tokens of a code text, the last four tokens repeated, no expert missing, then 100 passes of eight rows. Stores of 8,866 and about 4,400 experts |
| Invariants | The same kernels, dispatches and outputs. The set still asks for residency, so the memory stays wired |
| Falsifier | The time without a command stays above 15 ms with no set on the queue |
| Measurement | `plain_step handoffs`: for each command, the end of the one before, the commit, Metal's scheduling and the start on the device. Swap, compressed and process memory after every reading, and the first steps after a pause of 60 seconds |
| Decision | No set on the queue by default if that shortens the step with the host, does not lengthen the usual step, and swap stays level |

## Results

On 2026-12-24 on the Mac mini, macOS 27.2.1, commit `533521d`. Splash and `lwied` were stopped. Swap did not grow. Milliseconds, the range of the medians of the rounds. Each arm had 100 steps and 100 passes of eight rows in a round.

| | 8,866 experts, set on the queue | Off the queue | 4,400 experts, set on the queue | Off the queue |
| --- | ---: | ---: | ---: | ---: |
| Process memory | 17.9 GB | 17.9 GB | 10.3 GB | 10.3 GB |
| Step served by the host | 22.70 to 28.74 | **18.13 to 18.21** | 16.63 to 16.88 | 16.61 to 17.22 |
| The same, mean | 25.3 to 39.3 | 18.6 to 18.8 | 17.2 to 17.4 | 16.9 to 17.6 |
| Eight rows, served by the host | 33.7 to 37.2 | 24.6 to 25.3 | 29.3 to 29.5 | 28.2 |
| Usual step | **12.75 to 12.80** | 12.82 to 12.86 | 14.66 to 14.83 | 14.67 to 14.74 |
| Usual pass of eight rows | 23.18 to 23.51 | 23.22 to 23.32 | 27.3 to 27.5 | 27.5 to 27.6 |
| First step after a pause of 1 s | 130, 131 | 41, 49 | 27 | 27 |
| First step after a pause of 60 s | 131, 143 | 135, 140 | | |

- **The set on the queue is the main cause.** With it, a command that the host commits right behind another often starts late: 0.28 to 0.61 ms in the mean, and 0.001 in the median. So a few commands wait for milliseconds. Without the set the mean is 0.002.
- **It depends on the bytes.** At 10.3 GB the two forms are level. That run also reads many experts, so its times do not compare with those of the full store.
- **What stays is the handoff**, 0.12 ms for each block, as Splash's documentation says.
- **The usual step does not gain.** Without the set it takes 0.05 to 0.07 ms more in every round, because each command names the buffers of the store. The prediction of a gain at its start was wrong.
- **The first step after a pause takes 130 to 143 ms**, which no plan had. Splash asks for residency every 500 ms, because one request holds the memory for about two seconds only (`runtime/metal/Residency.hpp` at `4250b866`, the comment of the class). LWIE asked once, when it allocated a buffer. A request that comes after a pause would pay this before its first token.

### With the repeated request

On 2026-12-25 on the same machine, commit `11dffa66`, 9,348 experts, three rounds in rotated and mirrored order. `Kept` is the thread that asks for residency every 500 ms. The range of the medians in milliseconds.

| | On the queue | On the queue, kept | Off the queue | Off the queue, kept |
| --- | ---: | ---: | ---: | ---: |
| Usual step | **12.56 to 12.67** | 12.60 to 12.64 | 12.63 to 12.80 | 12.67 to 12.71 |
| Usual pass of eight rows | 20.71 to 21.35 | **20.66 to 21.30** | 20.77 to 21.87 | 20.74 to 20.77 |
| Step served by the host | 27.34 to 29.14 | 24.88 to 27.35 | **17.96 to 18.16** | 18.01 to 18.16 |
| First step after a pause of 1 s | 124 | 25, 128 | 51 | 47 |
| First step after a pause of 60 s | 127 | **47, 35** | 141 | **26** |
| First step while another program takes 3 GiB | 1,769, 5,992 | **218, 100** | | |
| First step 5 s after that program ends | 187, 317 | **25, 32** | | |

- **The repeated request shortens the first step after a pause of 60 s from 127 to 141 ms to 26 to 47 ms.** The estimate was 15. One pause of 1 s with the request still took 128 ms, for no known cause.
- **It keeps the model in memory under pressure.** Without it the system took the memory back: 2.6 GB stayed wired instead of 19.6 to 21.2, and the first step took seconds.
- **The usual step and the pass of eight rows are level with it.**
- **It costs 3.6 to 4.1 s of processor time in a pause of 60 s**, 6% to 7% of one core, against 0.01. So the thread stops 10 minutes after the last command, and then the system can also take the memory back. The served engine agrees: `lwied` took 4.42 s in a minute without requests, right after four replies (one measurement, at c35bbf1d).
- **It does not repair the step served by the host** while the queue has the set. That step still needs the set off the queue.
- **Splash asks as often and as long**: every 500 ms, for a set of all its buffers, until 600 s after the last command (`runtime/metal/Residency.hpp:16-24` and `106-120`, `MetalBackend.hpp:401` at `4250b866`). So the same kind of cost is likely there, but its processor time in a pause is not measured.
- Swap stood still at 1,198 MB through the rounds and the pauses. It rose only while the other program ran, to 3,376 MB, and was 1,750 at the end. The memory of the process was 18.73 GB.

**Decision.** The set stays on the queue, because the usual step is the fastest there. The repeated request is on by default.

## Evidence

- Code: [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs), `Device::attach`, and [the program](../../modules/apple-m5-pro/qwen4/compute/examples/plain_step/handoffs.rs)
- [How to run it](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#run-the-plain-step)
- Raw output on the Mac mini: `~/lwie-handoffs-results`
- **Missing.** Why one pause of 1 s took 128 ms with the request, and what the thread costs in energy.

## History

- 2026-12-24 · Opened. The form without the set and the program are written, and pass their tests in the Linux emulation, which has no residency of its own.

- 2026-12-24 · Measured. The falsifier is not met: 5.4 ms a step stay without a command, not 15. The decision needs one more run, because the usual step loses 0.05 ms. A thread that asks for residency every 500 ms is written. It should take the wait after a pause to about 15 ms, and it may remove the late commands with the set on the queue. Then the usual step could keep its form.

- 2026-12-25 · Confirmed with the repeated request, which goes on by default.

- 2026-12-31 · The end after 10 minutes is out. The coordinator of the work passed on the maintainer's decision for all of LWIE: the memory of a loaded model stays resident until it unloads, and `LWIE_KEEP_RESIDENT_SECONDS` sets a limit. So the 6% to 7% of a core go on for as long as the model is loaded, which gives the slower request under Next step more worth.

## Next step

`plain_step handoffs --rounds 0 --squeeze 3` on the Mac mini. It has to answer three questions:

- **A slower request.** One request holds the memory for about two seconds, so a request every 1,000 or 1,500 ms may keep the gain at a half or a third of the processor time. The slowest one that keeps both first steps wins, after 60 s and beside 3 GiB.
- **The end of the requests.** How soon the system takes the memory back. Splash ends residency itself and runs one small dispatch (`runtime/metal/Residency.hpp:108-121` at `4250b866`).
- **The slow first step after 1 s.** One of three such pauses with the request took 128 ms.
