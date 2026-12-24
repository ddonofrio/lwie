# Run a mix of Qwen4 in one dispatch

The 80 mixes of a pass take 1.85 ms at one row, and their weights need about 1.0 ms at the stated bandwidth of the memory ([issue #80](https://github.com/ddonofrio/lwie/issues/80), [issue #130](https://github.com/ddonofrio/lwie/issues/130)). This change adds [a form without barriers inside a mix](../../modules/apple-m5-pro/qwen4/compute/src/whole_mix.metal) and the runs that decide on it. [QWEN4-32](../investigations/qwen4-32.md) holds the hypothesis.

## Decisions

- **The protocol is that of the expert pass.** A group polls a mark, and after a bounded number of polls it leaves its part to the group that ends the stage before. So a mix ends in any order of the groups, and no pass is lost.
- **The marks go back to zero in the dispatch.** The group that ends the last part does it, so all mixes of a pass share one small buffer.
- **The halves keep their source.** Their kernels became shells around functions. The host puts these functions into two namespaces, because each half has its own format, unit and parts.
- **Both halves share one group size**, since a dispatch has only one.
- **The second half can read its weights before it waits.** The reads feed a store that practically never runs, so the compiler keeps them. An arm without them shows what they are worth.
- **Off by default** until the Mac mini has timed it.

## Validation

In the Linux emulator one dispatch agrees with the two halves over six mixes in a row, also when the groups run from last to first. That order found a race: a thread could reuse the marks while another still read them. The choices are tested on every machine.

## Open work

The times, the check `mixes-whole` on the real model, and the run `block_chain place`, which looks for why the mixes take longer in a pass than alone.
