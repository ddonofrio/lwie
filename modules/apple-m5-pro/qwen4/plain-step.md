# The plain step

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

A plain step reads one token and gives the best ones to follow it. [The engine](compute/src/engine/device.rs) joins the kernels of the other notes into one chain, and [its tests](compute/tests/engine.rs) compare it with the scalar reference on a small made model. On the M5 Pro they pass, the real model gives [Splash's predictions](../../../benchmarks/results/qwen4-plain-step/README.md#predictions) within the project's mark, and a step takes 12.8 ms.

## What a step runs

| Group | What it computes | Dispatches |
| --- | --- | ---: |
| Start | The four streams of the token, and beside them its n-gram rows | 1 + 5 |
| 30 recurrent blocks | [Mix](dense-products.md#the-mixes), two products, [recurrent step](recurrent-step.md), output product, mix, [experts](expert-store.md#the-expert-step) | 12 each |
| 10 attention blocks | Mix, four products, [store and attend](attention.md), output product, mix, experts | 15 each, or 18 or 19 [past 2,051 tokens](attention.md#past-2051-tokens) |
| End | The place of the kept index row, the output mix, [the head and its selection](head.md#the-head-of-the-engine) | 1 + 2 + 7 |

That is 526 dispatches when the kernels wait for the experts. The passes of a block take three of them, and the route leaves one or two empty: a block that misses no expert runs one chained pass, and another block runs two. So 446 to 486 have work. Splash counts 863 for its plain step ([its profile](splash-profile.md)). The output products and the experts add into the streams themselves, so no dispatch only adds. Where the mixes norm the streams first, `plain` lets that dispatch add the outputs.

The [n-gram rows](ngram.md) come from the SSD while the host encodes. Their kernels run beside the embedding and block 0, which do not need them, and block 1 waits for them.

## Commands

A step is two commands: block 0 starts while the host encodes the rest. `Form` holds the other ways to run it, so that one engine can time them side by side. `patience` changes the order of the sums in the recurrent state, so also the last bits of a result. The others change no bit.

| Field | What it does |
| --- | --- |
| `early` | Commits the embedding and block 0 at once, and the rest when it is encoded and the n-gram rows have come. On by default, because it takes 0.3 ms less than one command |
| `blocks` | With `early`, how many blocks each later command holds. They go out while the host encodes the others, once the n-gram rows have come |
| `patience` | How many kept rows wait on the tape before the recurrent state is written |
| `host_step` | The host serves the experts of every block between two commands, as Splash does |
| `plain` | The outputs that the next mix adds where it norms the streams first: those of the mixers, those of the experts too, or none. The mixes do not norm so by default |
| `apart` | Gives each part a command of its own, to time it. The sum is longer than a step |

A kernel that waits too long for an expert gives up, and what the pass computed is lost. The recurrent state and the keys and values are still as before it, so the engine runs the same token again with the host between the blocks. `Stepped::repeated` tells it.

## When two runs give the same bits

Two runs of a text give the same bits, whichever experts they miss, because the [expert step](expert-store.md#the-expert-step) rounds alike in both forms of its passes. Another `patience` changes the last bits, and with them can swap a near-tie.

The test on the small model compares every row with a reference that takes the experts that the device took. Rounding can swap two experts with almost the same router score, and the row then changes for the blocks and tokens after it, by up to 0.29 in relative error. The test asks two things of a swap: the experts have to be exactly the best of the device's own scores, and those scores have to agree with the reference within the limit of the rows, 0.02, or 0.03 for [passes of several rows](verify-pass.md).

Those limits are wide because the rounding of a block goes through all the blocks after it. So the test also checks each block alone. The reference starts it from the streams that the engine had there, and the comparison is of what the block adds to them, in passes of 1, 2, 4, 8 and 14 rows. The limit is 0.008 for a block and 0.003 for the final mix, where the emulator gives up to 0.0058 and 0.0017. In the emulator, a sum of the experts that is 2% too large passes the comparison of whole passes and fails this one at 0.020.

## What a session keeps

- **The recurrent state** with the rows that still wait on the tape. `Engine::settle` applies them. A copy of the state needs that first.
- **Keys and values**, up to 131,072 tokens. The rows of a pass need places among them too. They take [their memory](attention.md#memory-from-the-experts) from the expert store. Fidelity, memory and times past 2,051 tokens are in [their report](../../../benchmarks/results/qwen4-long-context/README.md).
- **The last two tokens**, which complete the n-grams, and the history of the n-gram convolution.
- **The rows of the draft.** The mix that blocks 20, 24, 28, 32 and 36 read, for each of the last 16 tokens. The five rows of a token lie together, at `Session::place`. The mix writes them there, so no dispatch copies them.

The buffers of the engine and of a session take 125,091,616 bytes beside the weights, the experts, the head, and the keys and values. [The plan](compute/README.md#memory-plan) takes that figure from [the engine](compute/src/engine/mod.rs), and a device test compares it with the buffers that it holds. On the M5 Pro, Metal reports 1.9 MB more than they hold. The part of the process covers those.

## Measurements

[The report](../../../benchmarks/results/qwen4-plain-step/README.md) has the fidelity gate, the time of each part and the cost of the waits. [QWEN4-39](../../../.agents/investigations/qwen4-39.md) holds the investigation. [The development guide](compute/DEVELOPMENT.md#run-the-plain-step) has the commands.
