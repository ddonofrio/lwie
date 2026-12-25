# QWEN4-50 · How much time do the ends of heavy dispatches lose, and can the next dispatch start inside them?

**Status.** Rejected · **Stage.** Integration · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 8 rows · **Opened.** 2026-12-24

## Reason

[Issue #116](https://github.com/ddonofrio/lwie/issues/116), from [issue #54](https://github.com/ddonofrio/lwie/issues/54). While the last threadgroups of a dispatch end, the other cores wait, because the next dispatch reads what this one writes.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Isolated kernels lose time at each wait: 0.5 ms at one row and 1.3 ms at 8 over the expert passes of 40 blocks ([QWEN4-26](qwen4-26.md)), 1.4 to 2.6 ms over the dense projections ([QWEN4-31](qwen4-31.md)). A wait after a dispatch that does almost nothing costs 1.0 to 1.2 µs. No whole pass has been timed without its waits |
| Mechanism | A wait lasts until the slowest threadgroup ends. Most values that the next dispatch reads are ready before that. If it starts without a barrier and each threadgroup looks only for the values that it reads, idle cores do work of the next dispatch. Competing explanations: the time goes to a flush of caches or to the start of a dispatch, which overlapping does not remove, or the memory bus is busy during the tail, so nothing is free there |
| Prediction | The waits of a whole pass cost 1 to 3 ms at 4 rows. The early mixes win back a quarter to a half of what the 80 waits before them cost. The early recurrent step wins less than 0.2 ms, because its 30 waits are few |
| Limit of the gain | The pass without any barrier, and without the barriers of one kind |
| Control | The form of the engine with a barrier at each dependency, in the same process, with a repeated arm for the noise |
| Inputs | The real file and the texts of [QWEN4-39](qwen4-39.md) |
| Invariants | Every form but the early mix keeps every bit. The early mix adds in another order, and stays within 5e-3 of the usual one as a root mean square for each row. No pass gives up a wait |
| Falsifier | The whole pool is under 0.3 ms at 4 rows, or a form that overlaps takes as long as the same kernels with a barrier between them |
| Measurement | Below, under the next step. Device time and total time of whole passes, in mirrored order |
| Decision | A form stays on at the sizes of a pass where it shortens the whole pass by more than five times the difference of the repeated arm and every round agrees in the sign. Below that size of effect, more rounds decide |

## What can overlap

[The note](../../modules/apple-m5-pro/qwen4/tails.md) goes through every wait of a block, with what its next dispatch reads.

- The chain of a block is serial: each dispatch reads the one before it. So no wait can go without another way to know that the values are there. The one exception is the recurrent state, which a pass writes once in several tokens and which no other row reads.
- A dispatch that needs every value in every threadgroup gains nothing from starting early. The first half of a mix does, in its present form, so the early form cuts its work by columns.

## Evidence

- `Form::early_route` of the engine and its counts (`src/signals.metal`) are in `main` from `a059a973` (#168) to the change that rejects it. The other forms are at `010bfbe8`, in the history of the issue's branch
- [The times on the M5 Pro](../../benchmarks/results/qwen4-tails/README.md)
- [Command](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-the-verify-pass)

## History

- 2026-12-24 · Opened with the kernels, the forms and the programs. They passed their tests in the CPU emulation, which does not overlap dispatches. No device has run them.
- 2026-12-24 · [Issue #87](https://github.com/ddonofrio/lwie/issues/87) ran the whole step on the M5 Pro. The device takes 12.51 ms at one row and 10.10 ms without any barrier, so all waits together cost at most 2.4 ms there. That is eight times the limit under which this work would stop, though the limit was set for 4 rows. The expert passes take 3.05 ms inside the step and 2.77 ms alone, so the rest of the time goes to other waits. Which ones is not known yet.
- 2026-12-24 · [The design's comment](https://github.com/ddonofrio/lwie/issues/116#issuecomment-8046988919) adds four hypotheses: grids of whole waves of threadgroups, a second half of a mix that adds its inputs in order while it polls, barriers for listed buffers, and group sizes chosen in the chain of a block. The replay now runs passes of several rows and has an arm with listed buffers. The thread of [issue #80](https://github.com/ddonofrio/lwie/issues/80) writes the waits inside a mix.
- 2026-12-24 · Two more forms that work in the matrix units and keep every bit: `early_inputs` and `early_output`. A product starts beside the dispatch that writes its rows and waits for each 128 columns before it reads them. Prediction: at 4 rows they win back a third to a half of the 80 waits that they cover. They lose if a SIMD group that polls keeps the last groups of the first dispatch from a core. In the emulation, steps of one row and pairs of products of 1 to 16 rows keep every bit.
- 2026-12-24 · Merged with the attention in the matrix units, which has no counts. So in texts over 128 tokens from 3 rows on, over 512 at 2 and over 1,024 at one, `early_output` covers the 30 recurrent blocks only. A further form, `early_route`, starts the router of the experts beside the mix, for 40 waits a pass. Prediction: it wins back less of each wait than a product does, because a SIMD group reads 512 columns at once.
- 2026-12-24 · The merge had changed the default of the mixes: from two rows on the second half applies the scales. The early first half has applied them already, so `early_mix` gave wrong rows from two rows on. The check of passes of several rows found it. The overlap now has second halves of its own, without scales.
- 2026-12-24 · First run on the M5 Pro, 10 minutes ([results](../../benchmarks/results/qwen4-tails/README.md)). All waits cost 2.7 ms of 12.5 at one row, 3.9 of 19.7 at four and 3.3 at eight, above the prediction of 1 to 3 ms at four. The largest kind stands before the expert products: 0.6 ms at one row and 1.1 at four. At one row no form wins: `early_route` is level, `early_state` and `early_mix` lose 0.15 to 0.19 ms, and `early_inputs` and `early_output` about 0.5. So the predictions of a gain are wrong at one row. At four rows the waits are longer, and the forms are still untimed there. `block_chain early` did not run.
- 2026-12-24 · New form for the largest kind: `shared_beside` computes the shared expert beside the route. It needs no poll and no count, so it lacks what the forms above pay for. Prediction: it wins at 4 rows, where a route holds the device for longer than at one, and at most what the shared expert takes. It loses if the two compete for memory or if the smaller remaining pass has as long a tail as before.
- 2026-12-24 · [The design's review](https://github.com/ddonofrio/lwie/issues/116#issuecomment-8049970294) of these times. Beside the route it finds only the shared expert, at most 0.43 ms a pass by its bytes. Built from its list: `joined_gate`, which removes one of the three waits of the n-gram stage, and arms that keep the barriers, to tell the cost of the counts from that of the looks. `verify_pass tails` now runs every form on the same pass before the text goes on, because 13 passes had left a noise of 0.12 to 0.17 ms. A shorter choice of the experts in the route belongs to [issue #130](https://github.com/ddonofrio/lwie/issues/130).
- 2026-12-25 · At `b4902e38`, merged with the long contexts, the tests of the engine, the expert step, the attention, the n-grams and passes of 1 to 16 rows pass in the emulation. `shared_beside` and `joined_gate` keep every bit there, and no step ran again. The device tests are still open.

- 2026-12-25 · Second run, 40 minutes, every form on the same pass. At 4 rows `early_route` saves 0.10 ms. `early_output`, `joined_gate` and `settle_beside` are level. `early_state` loses 0.38, `early_mix` 0.45, `shared_beside` 1.09 and `early_inputs` 2.05. So the prediction that the forms win back a quarter to a half of their waits is wrong. The arms with barriers name the cause: the counts are nearly free, and the coherent rows with the looks at the counts cost more than the overlap brings.
- 2026-12-25 · The device tests found three errors that the emulation had not: `early_inputs` changes bits, one cut of the early mix needs 33,028 bytes of threadgroup memory against 32,768, and so the claim that every form but the early mix keeps the bits was wrong.
- 2026-12-25 · `early_route` again on four texts, 160 passes each: 0.10, 0.08, 0.05 and 0.07 ms at 4 rows, and nothing at 1, 2 and 8. The signs agree on every text. It is not five times the largest difference of the repeated arm, 0.02, on each of them, so more passes decided, as the rule says.
- 2026-12-25 · All forms but `early_route` left the code. It is written again for 3 and 4 rows only, on the router of 64 threadgroups. There it is not timed.
- 2026-12-25 · On the tree with the later pieces the router saves 0.00 to 0.04 ms at 3 and 4 rows beside the default, and 0.03 to 0.09 beside expert outputs in f32. Three texts, 150 to 159 passes each. The gain is smaller than before and close to the noise, but it has the same sign in all twelve comparisons, and nothing else gets slower.
- 2026-12-25 · The review of [PR 168](https://github.com/ddonofrio/lwie/pull/168) asks for more before it goes on, because a fault of the coherent rows would be silent: the gain on top of the short mixes, the lost passes over 100,000 passes, also beside another program, and equal bits on the real model over that run. Off until then.
- 2026-12-25 · On the engine with the short mixes, `254ee0f4`, three texts and 155 to 158 passes each: the early router takes 0.02 to 0.07 ms off the device time and adds 0.01 to 0.08 ms from the call to the result, in all six comparisons. It left the code, and the long run for its bits did not take place.
- 2026-12-25 · The same day the test of the early router failed on GitHub's virtual Mac: a pass of 3 rows was lost and ran again. The earlier runs there had passed.

## Next step

None. The waits cost what the prediction said, but no form wins a part of them back in a whole pass. Reopen only with a way to read rows of a running dispatch without coherent memory. Or, for the early router, if [issue #123](https://github.com/ddonofrio/lwie/issues/123) removes the late signal of the end of a pass: the device gained 0.02 to 0.07 ms and only the host lost it. The code is in the history of [PR 176](https://github.com/ddonofrio/lwie/pull/176).
