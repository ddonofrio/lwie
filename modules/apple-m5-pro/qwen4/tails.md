# The ends of heavy dispatches

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Investigation [QWEN4-50](../../../.agents/investigations/qwen4-50.md) · [The plain step](plain-step.md)

A barrier waits for the last threadgroup of the dispatch before it, and the other cores are idle until then. On the M5 Pro all waits together cost 2.7 ms of a pass of one row and 3.9 ms of one of four. Seven forms let work start inside those ends, and [whole passes](../../../benchmarks/results/qwen4-tails/README.md) timed them. **None of them makes a pass of today's engine shorter**, so none is in the code. The router of the experts came closest, with 0.05 to 0.10 ms at 4 rows on an older engine.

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

It served passes of 3 and 4 rows. The groups of [the second half of the mix](compute/src/stream_mix.metal) added the columns that they had finished to a count, one for each 128 columns. No barrier followed. A SIMD group of the router polled the counts of the 512 columns that it reads, and then went on.

**It saves device time and loses more elsewhere.** [On the engine of 25 December](../../../benchmarks/results/qwen4-tails/README.md#the-router-on-the-engine-of-25-december), with the short code of [the mixes](dense-products.md#the-mixes), the device takes 0.02 to 0.07 ms less. From the call to the result the pass takes 0.01 to 0.08 ms more, in all six comparisons. Where that time goes was not looked for.

It also rested on one thing that reading the code cannot show: that a kernel sees rows which another dispatch wrote a moment ago, with no barrier between them. If that failed, the rows would be wrong and nothing would say so. And on GitHub's virtual Mac a test of the small model lost a pass of 3 rows, so the engine ran it again. The poll does give up where the mix gets no cores in time. A form without a gain does not justify the long run that would test it.

**No order between the two dispatches keeps the overlap.** A barrier is that order, and it is the wait. The groups of the mix could route the columns that they finish last, inside one dispatch. That was not built: it would put both kernels into one, for less than 0.1 ms.
