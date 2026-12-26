# How to find a faster way

**Attack the largest expected gain first. Add up the small gains.** Keep every improvement demonstrated at its own scale, however small, when it preserves outputs, quality, latency and memory across the other supported cases. Apply each gain where it helps.

Specialization buys us freedom. We know the dimensions of each layer, the consumer of each intermediate result and the machine that runs it. Use those facts to ask a better question before writing a faster kernel.

## 1. Find the work worth doing

Start with an actual request. Draw its timeline from arrival on a loaded model through the last emitted token. Separate waiting, prompt processing, first output, generation and delivery. Mark the critical path. Price an opportunity by the time saved per occurrence times the number of occurrences on that path. Include the cost of deciding which path to run.

Work backward from the output the caller needs. A request for the winning token, a request for the top twenty and a request for all scores have different consumers. For every intermediate, name the reader, the range it uses and the last moment it stays live. Which calculation can disappear? Which two passes can share a read? Which representation can stay packed until its consumer needs it?

Write the operation as a mathematical problem. Describe dimensions, data dependencies, reuse, reduction order, alignment and the precision contract. Now look beyond inference. A video decoder can teach us about streaming tiles. A database index can answer a question directly over compressed data. A real-time pipeline can hide latency by overlapping independent stages. Consult the processor manuals and primary papers. Record the particular assumption a technique depends on and a way to test it on this device.

Inspect the whole machine. Count bytes crossing each memory boundary, command submissions and idle periods. An idle CPU might prepare the next tile while the GPU reads the current one. Measure bus contention, placement, synchronization and the cost of handing off the result. Inspect the emitted instructions for critical CPU loops. Compare a smaller version of a costly idea, such as a table containing just the entries the current request touches.

## 2. Turn a clue into a hypothesis

Read the [investigation journal](../.agents/investigations/README.md) first. It is the experiment index for every module, and [its rules](../.agents/investigations/README.md#before-you-start) decide whether you continue an entry or open one. An unexpected slowdown is a useful clue. Write at least two explanations and choose the cheapest test that tells them apart. Estimate an upper bound from real call counts and measured costs. Rank experiments by potential benefit to the request.

Give each testable idea and variant a permanent ID and its own journal entry. Keep the question's origin and implementation author distinct. Write the following record in that entry **before implementation**. Append dated observations as they arrive. Link follow-up IDs to the original.

| Field | What belongs here |
| --- | --- |
| Observation | Trace, request, device, shapes, caller and evidence location |
| Mechanism | What work changes, why it should help, competing explanation |
| Prediction | Signed change, units, minimum useful effect, noise budget and cost ceiling |
| Control | Source revision, clean build directory, executable digest, flags, compiler, OS, driver |
| Inputs | GGUF and token file digests, context, order, profile, sampler, seed, output count |
| Invariants | Token IDs, bytes, live state, memory, control cases, numerical contract |
| Falsifier | The smallest result that would refute the mechanism |
| Measurement | Clock endpoints, sample count, warm-up, order, exclusions and stopping rule |
| Decision | Stage, verdict, scope, risks, next decisive test and reopening condition |

Keep analysis, prototype and device test as separate stages. A hypothesis can remain open through several stages. A decision covers only the shapes, settings and sensitivity tested.

## 3. Prove correctness before timing

Write a failing fixture for the intended behavior. Compare an independent scalar reference, a device kernel and an integrated run. Exercise the last partial tile, alignment boundaries, cache transitions, short and long inputs, first use and real reset. Vary text and length independently. Check every ID and decoded byte in deterministic mode. For sampling, hold seed and sampler semantics fixed. Record the first difference and enough prefix state to replay it.

Protect the released implementation as the regression control. Pin an independent reference for model behavior. Keep the two comparisons distinct. Inspect the actual dispatches, bindings, allocations and effective choices in a diagnostic run. Record timings in the ordinary build with the same production paths a user receives.

## 4. Choose an instrument that can see the effect

Write the expected change in nanoseconds, microseconds, milliseconds or seconds. Target noise at most one fifth of that effect. For a 20 microsecond saving, build a measurement with at most 4 microseconds of noise. Measure a kernel or a batch of calls when a full request has coarser resolution. Include setup, barriers and consumption in a second test at the next level.

**A/A.** Hold the Mac at one speed with the [steady testbed](../benchmarks/steady.md) in this and every later timing. Run the unchanged baseline against itself first. Capture raw clocks, power source, thermal state, memory pressure and drift. Isolate other heavy work. Verify the instrument can resolve the prediction. If the spread is larger than the budget, improve the instrument and give the next protocol a fresh ID.

**A/B.** Pin the builds in separate output directories and verify the loaded binaries. Use equal warm-ups. Alternate adjacent controls and candidates in mirrored orders such as `ABBA` then `BAAB`. Each process can serve a first request and a second after reset. Charge reset to the second request and analyze those visits separately. Retain every sample and the reason for any predeclared exclusion.

For a latency comparison, define the signed saving as control time minus candidate time. Report each arm's median and range, the paired differences, sample count and uncertainty. One conservative noise check takes the largest of the two ranges and the maximum absolute deviation of paired differences from their median. Qualify an improvement only when the direction repeats and the noise fits both the planned budget and one fifth of the observed gain. This precision check complements a predeclared uncertainty analysis.

## 5. Confirm the whole path

Measure the default SDK load and the explicit winning settings. Report load separately. Use the same input IDs, context, resident state and output length. Keep these endpoints distinct.

| Metric | Interval or counter |
| --- | --- |
| Prompt processing | First prompt work to completion of the last prompt computation |
| Time to first token | Loaded request arrival to first emitted token, including waiting |
| First interval | First to second emitted token |
| Generation | First to last output, counting `N − 1` intervals for `N` outputs |
| Request | Arrival through final delivery |
| Memory | Resident and peak process memory, device allocation and measurement scope |

If the first token is the earliest observable endpoint, label the rate as input tokens through first output. For a service claim repeat the measurement through the client, including queueing and transport. For interacting changes, test each individually and together. Recheck neighboring shapes and earlier gains. A kernel gain earns a kernel claim. An engine gain requires an engine measurement.

## 6. Close the loop

Publish a summary with the commands, build identities, raw evidence location, normalized results, limitations, decision and review link. Keep raw data in a separate local evidence directory per run. Link the summary from the journal entry and set the entry's status and index row in the same commit. Preserve rejected and inconclusive work alongside accepted changes. Reopen a line when new evidence changes an assumption. State what changed and which test now distinguishes the alternatives.

- **Confirmed** means the proposed effect passed the prespecified checks at the named scope. Integration requires the [module acceptance criteria](DEVELOPMENT.md).
- **Rejected** means a decisive observation refuted the prediction or violated a required invariant. Preserve the smallest reproducer.
- **Inconclusive** means the instrument, sample or coverage leaves the question open. Record the next experiment.

## Example · reuse a decoded tile

This is a worked example with illustrative values. It teaches the decision process.

**TILE-01, observation.** Two adjacent consumers read the same packed tile. A trace suggests repeated expansion. Another explanation is submission latency. Count the reads and time both consumers in one command buffer with the same dependencies.

**Prediction.** Sharing expansion for a full tile should save 20 µs over the pair. A partial tile may pay more for indexing than it saves. Keep the original route for partial tiles. Target 4 µs noise. Require identical output bits, state, allocation and downstream timings. A replay that saves only command submissions refutes the proposed mechanism.

**Test.** Use a fixed pair of synthetic tiles, a scalar calculation and a real GPU fixture. Check the last element, an unaligned start and a partial tail. Verify that only the full tile takes the shared path. Pin the device, builds and input digests before running. Time ordinary pairs after the baseline stability check.

**Illustrative reduction.** Four matched controls take 101, 100, 102 and 101 µs. Their candidates take 80, 80, 81 and 80 µs. The paired savings are 21, 20, 21 and 21 µs. The median saving is 21 µs and the conservative noise is 2 µs. At 100 occurrences a request might save 2.1 ms. That is a forecast.

**Decision.** The full-tile pair passes its precision check. A full request varying by 10 ms leaves that forecast unresolved. Keep the local finding, test a representative sequence of pairs with all synchronization included, and repeat the public SDK comparison. Record a separate variant for shorter tiles if the trace shows that they dominate real work.
