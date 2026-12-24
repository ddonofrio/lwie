# The ends of heavy dispatches

[Back to the module](README.md) · Investigation [QWEN4-50](../../../.agents/investigations/qwen4-50.md) · [The plain step](plain-step.md)

A barrier waits for the last threadgroup of the dispatch before it, and the other cores are idle until then. This note lists every wait of a block and the forms that let work start inside it. **All of them are off by default.** On the M5 Pro all waits together cost 2.7 ms of a pass of one row and 3.9 ms of one of four ([results](../../../benchmarks/results/qwen4-tails/README.md)). At one row no form wins any of it back. From two rows on they have not been timed.

## The waits of a block

The times are the milliseconds that a pass saves without that kind of wait, at 1 and at 4 rows. Two waits of one kind share a time.

| Wait | 1 row | 4 rows | What the next dispatch reads | Can it start early? |
| --- | ---: | ---: | --- | --- |
| Output product → mix of the experts | 0.1 | 0.1 | The four streams, in every threadgroup | Yes, if the mix is cut by columns: `Form::early_mix` |
| Expert products → mix of the next block | 0 | 0 | The same | Yes, in the same way. The n-gram stage before block 1 keeps its wait |
| Input products → recurrent step | 0.2 | 0.35 | A head reads its own query, key, value and gates | Yes, each head alone: `Form::early_state` |
| Input products → store → attend | 0.1 | 0.1 | A head reads its own query, key and value. The index row needs its whole product | Not built. Ten blocks have it |
| Recurrent step or attention → output product | 0.25 | 0.95 | Every threadgroup reads the whole row, 64 columns after the other | Yes, each run of columns once it is there: `Form::early_output` |
| First half of a mix → second half | 0.3 | 0.3 | Every threadgroup reads all 256 values and the weights | No. The first half ends with one small threadgroup |
| Second half of a mix → input products | 0.2 | 0.4 | The same | Yes, in the same way: `Form::early_inputs` |
| Mix → route | 0.2 | 0.6 | The same, for 256 scores | Yes, each SIMD group once its 512 columns are there: `Form::early_route` |
| Route → expert products | 0.6 | 1.05 | The chosen experts | Only the shared expert, which every row takes: `Form::shared_beside` |
| Gate and up → down | 0.15 | 0.65 | The hidden rows of the same expert | [The chained kernel](expert-pass.md) does it already |

Three pieces of a pass read nothing of the dispatch that ends beside them, so they need no count:

- **The recurrent state.** A pass that writes it first applies the rows that waited. `Form::settle_beside` gives that write a dispatch of its own beside the mix before the step, and the step then only reads.
- **The shared expert.** `Form::shared_beside` computes it beside the route. It has a dispatch of its own that reads the rows of the mix and rounds them itself, because the route is writing the rounded ones at that time. The route then leaves the shared expert out of its list, and the products after it add the outputs as before.
- **The index row of the last pass.** It moves to its place beside the last mix, as before. The first n-gram dispatches run beside the embedding and block 0, also as before.

`Form::joined_gate` removes a wait in another way. The gates of the n-gram rows and their sum into the streams become one dispatch, with [one group for each row](compute/src/ngram/ngram.metal). A row can read the gates of other rows of the pass. So the group that brings the last gate of a row also adds that row, and no group waits for another.

## How a dispatch knows what is ready

Each threadgroup of the first dispatch adds the columns that it has finished to [a count](compute/src/signals.metal), one for each 128 columns. No barrier follows. A threadgroup of the second dispatch polls the counts of the columns that it reads, and then goes on. The rows between the two are in coherent memory, because without a barrier a cache of another core could hold old values.

Metal does not promise that the first dispatch gets the cores first. If the second one took all of them, its polls would never end. So a poll gives up after about a quarter of a second and marks the pass as lost. The engine then runs it again without any overlap, as it does when an expert comes too late. `Stepped::repeated` tells it.

## The early mix

The usual first half of a mix has a threadgroup for some outputs that reads all 8,192 values of the streams. [The early one](compute/src/early_mix.metal) has a threadgroup for some outputs of 256 columns. It leaves its sums in memory, and the last threadgroup to end adds them up. That costs another reading of the partial sums and more threadgroups, so it can lose more than it wins. `block_chain early` therefore times it also after a barrier, in cuts of 128, 256 and 512 columns.

The sums of a mix then have another order, so its rows differ by rounding. The other forms keep every bit.

## Products that follow

`early_inputs` and `early_output` start [a dense product](compute/src/dense_product.metal) beside the dispatch that writes its rows. The product goes through its inputs in the usual order. Before it reads 128 columns, a SIMD group looks whether they are counted, and it waits if they are not. The partial sums stay in the matrix units or in registers, so nothing more goes to memory and no sum changes its order. One look takes in the counts of all columns, one to a lane, so a group that starts after the row is complete looks once.

`early_route` does the same for the router of the experts. Its lanes read 512 columns at once, so it wins less of the tail, but 40 blocks have this wait. It does not go together with `shared_beside`, which would have to poll too.

The waiting groups hold their cores. We expected that to cost nothing, because no other work is ready and the threadgroups of the first dispatch have started before. At one row both products lose about 0.5 ms a step all the same. `Form::held` keeps the barriers while the kernels of a form run, to find out which part costs it. The idea for the matrix units is Splash's, whose attention adds slices of one product in turn.

## Limits

- The products that count their columns have no form for [rows in BF16](dense-products.md#rows-in-bf16). Nor do they round alike at every size of a pass, as `Settings::registers` asks. The engine refuses both combinations.
- With `Chaining::Resident`, the blocks that miss no expert run the chained kernel after the barrier that the missing ones need, because the next mix starts beside the last dispatch.
- Only the attention in registers counts its columns. Longer texts and larger passes attend in the matrix units, and `early_output` then leaves those blocks their wait. The recurrent blocks, three of four, keep the overlap.
