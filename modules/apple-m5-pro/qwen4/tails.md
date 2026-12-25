# The ends of heavy dispatches

[Back to the module](README.md) · Investigation [QWEN4-50](../../../.agents/investigations/qwen4-50.md) · [The plain step](plain-step.md)

A barrier waits for the last threadgroup of the dispatch before it, and the other cores are idle until then. On the M5 Pro all waits together cost 2.7 ms of a pass of one row and 3.9 ms of one of four. Seven forms let work start inside those ends, and [whole passes](../../../benchmarks/results/qwen4-tails/README.md) timed them. **Only the router of the experts gains anything, 0.05 to 0.10 ms at 4 rows.** The other forms are out of the code.

## The waits of a block

Milliseconds that a pass saves without that kind of wait, and what the form that started early did to a pass of 4 rows:

| Wait | 1 row | 4 rows | What started early | Pass of 4 rows |
| --- | ---: | ---: | --- | ---: |
| Mix → route | 0.2 | 0.6 | The router, each SIMD group once its 512 columns are there | **-0.05 to -0.10** |
| Recurrent step or attention → output product | 0.25 | 0.95 | The product, 128 columns at a time | Level. At one row +0.5 |
| Output product → mix of the experts | 0.1 | 0.1 | The mix, cut by columns | +0.45 |
| Input products → recurrent step | 0.2 | 0.35 | Each head of the step alone | +0.38 |
| Second half of a mix → input products | 0.2 | 0.4 | The products, 128 columns at a time | +2.05 |
| Route → expert products | 0.6 | 1.05 | The shared expert, beside the route | +1.09 |
| Gates of the n-gram rows → their sum | under 0.1 | under 0.1 | One dispatch for both | Level |
| First half of a mix → second half | 0.3 | 0.3 | Nothing: every threadgroup reads all 256 values | |
| Gate and up → down of an expert | 0.15 | 0.65 | [The chained kernel](expert-pass.md) does it already | |

**Why the others lose.** Counting the finished columns is nearly free. Reading them is not: without a barrier the rows have to lie in coherent memory, and a reader looks at the counts. Arms that kept the barriers lost 0.6 ms with the early recurrent step and 2.5 with the early products, and the overlap won back 0.2 and 0.5 of that. A router reads its rows once, for 256 outputs, so it pays the least.

## The early route

`Form::early_route` of the engine, for passes of 3 and 4 rows. The groups of [the second half of the mix](compute/src/stream_mix.metal) add the columns that they have finished to [a count](compute/src/signals.metal), one for each 128 columns. No barrier follows. A SIMD group of the router polls the counts of the 512 columns that it reads, and then goes on. One look takes in all counts, one to a lane, so a group that starts late looks once.

Metal does not promise that the mix gets the cores first. If the router took all of them, its polls would never end. So a poll gives up after about a quarter of a second and marks the pass as lost. The engine then runs it again with the host between the blocks, as it does when an expert comes too late. `Stepped::repeated` tells it. No pass was lost on the Mac.

The bits are those of the usual route. It needs kernels that wait, so `Mechanism::HostStep` never uses it.

**It is off.** It takes 0.03 to 0.05 ms off a pass of 3 or 4 rows. But a kernel reads rows that another dispatch has just written, without a barrier, and nothing would tell if it read them too soon. It goes on if three things hold on the Mac mini: the gain on top of the short mixes, next to no lost pass in 100,000 passes, also while another program loads the GPU, and equal bits of the real model over that run.
