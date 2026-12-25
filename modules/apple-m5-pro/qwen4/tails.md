# The ends of heavy dispatches

[Back to the module](README.md) · Investigation [QWEN4-50](../../../.agents/investigations/qwen4-50.md) · [The plain step](plain-step.md)

A barrier waits for the last threadgroup of the dispatch before it, and the other cores are idle until then. On the M5 Pro all waits together cost 2.7 ms of a pass of one row and 3.9 ms of one of four. Seven forms let work start inside those ends, and [whole passes](../../../benchmarks/results/qwen4-tails/README.md) timed them. **Only the router of the experts gains anything**: 0.05 to 0.10 ms at 4 rows then, and at most 0.09 ms at 3 and 4 rows on the later engine. It is off until a long run on the real model has shown its bits. The other forms are out of the code.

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

The bits are those of the usual route. It needs kernels that wait, so `Mechanism::HostStep` never uses it. **It is off.** [On the engine with the later pieces](../../../benchmarks/results/qwen4-tails/README.md#the-router-on-the-later-engine) it saves up to 0.09 ms at 3 and at 4 rows, and loses on no text. But it rests on one thing that reading the code cannot show: that a kernel sees rows which another dispatch wrote a moment ago, with no barrier between them. If that failed, the rows would be wrong and nothing would say so. It goes on if three things hold on the M5 Pro:

- The gain is still there with the short code of [the mixes](dense-products.md#the-mixes).
- Over 100,000 passes of 3 and 4 rows, also with another program on the GPU, too few are lost to cost the gain.
- Every row of those passes has the bits of the usual route.

**No order between the two dispatches keeps the gain.** A barrier is that order, and it is the wait. The groups of the mix could route the columns that they finish last, inside one dispatch. That ends the polls and the lost passes, but the last group still reads what others wrote under the same fences, as [the chained expert kernel](expert-pass.md) does. It would put both kernels into one, for less than 0.1 ms.
