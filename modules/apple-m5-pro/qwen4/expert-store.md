# The expert store

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Journal entry [QWEN4-35](../../../.agents/investigations/qwen4-35.md) · [Issue #83](https://github.com/ddonofrio/lwie/issues/83)

The model has 10,240 routed experts of 1,703,936 bytes, and the [memory plan](compute/README.md#memory-plan) sets how many of them fit. The store keeps them in device memory, tells kernels where each one is, and brings a missing one from the SSD. [QWEN4-35](../../../.agents/investigations/qwen4-35.md) holds the measurements.

## Parts

| Part | Where | Builds on |
| --- | --- | --- |
| [The account](compute/src/expert_store/residency.rs) | Which expert has which slot | Any machine |
| [Replacement](compute/src/expert_store/replacement.rs) | Which experts leave | Any machine |
| [The reads](compute/src/expert_store/files.rs) | Threads that read experts from the file | Any machine |
| [The slots](compute/src/expert_store/slots.rs) | Device memory, conversion and the table | Apple silicon |

## Slots

A slot holds one expert in the [`tiles` layout](expert-pass.md#layouts). 32 slots share a buffer, a chunk, and the last chunk can have fewer. A kernel needs two buffers to find an expert.

| Buffer | Content |
| --- | --- |
| `table()` | 40 rows of 256 slot numbers, u32. `0xFFFFFFFF` marks an absent expert |
| `chunks()` | The device address of each chunk, 64 bits |

[`SLOTS_SOURCE`](compute/src/expert_store/slots.metal) is Metal source to put before that of a kernel. Its `lwie_slot(chunks, slot)` gives the bytes of a slot. Metal does not track memory that a kernel reaches by address. A pass that reads a slot in another command than its conversion has to bind something that the conversion's command writes, or the host has to wait between them.

## A load

`serve` takes the experts that one block uses, in key order, and returns when the table names all of them:

1. Replacement chooses the experts that leave, and the table marks them absent.
2. The threads read the missing experts into the staging memory, 8 at a time.
3. One command converts them into their slots.
4. The table names them.

`begin`, `read_staged`, `encode_staged` and `publish` are the same steps apart, for a pass that converts in its own command. Every load goes through the store in the order of the pass, also one that misses nothing, because replacement counts its uses. Such a load changes no slot and no table entry, so the host can account for it later than the device runs it. It has to do so before the next load that misses.

When a load misses an expert, no running command may use the store: neither the table nor an expert that the load does not name. This is simple and it rules something out. The missing experts of a block cannot be converted while the block before still runs, unless a later change proves which slots that block uses.

A read that fails leaves its expert absent, and the next load that uses it reads it again.

**Reads.** An expert is one span in each of three tensors of the first file. Each span is widened to whole pages, because an uncached read goes straight to memory only then. A piece of 1 MiB takes a whole span, and 8 threads help the caller. That reads 5% to 6% faster than pieces of 512 KiB, which is how Splash divides an expert ([QWEN4-35](../../../.agents/investigations/qwen4-35.md)).

**First fill.** `fill(best)` gives every slot an expert: those of the list, and then as many of each block. They leave before any expert that has been used, and the best one last. [`SavedUses`](compute/src/expert_store/uses.rs) gives the list from the uses of earlier replies. It takes 2.3 s for 8,866 experts on the Mac mini. It takes 112 MB more while it runs, which the empty [room of the image model](compute/README.md#memory-plan) covers. The staging memory of `serve` stays, 14 MB.

## The uses of earlier replies

A new process does not know which experts a reply will ask for, and a store that is filled alike for every block reads many of them. `Settings::uses` names a small file, 41 KB, that holds for each expert the chance that a reply uses it within 256 tokens, summed over the earlier replies. `Engine::load` fills the store by it. `Engine::end_reply` adds the reply that has just ended and replaces the file in one step.

- An expert ranks by that chance and not by its number of uses, because only the first use reads it.
- Replies shorter than 256 tokens weigh less. Beyond a weight of 16 replies the earlier ones count half, so the file follows a person who turns to another kind of text.
- Without the file, or with a damaged one or one of another model, the store starts as before, and the next reply replaces the file. `Engine::uses_at_start` tells how many experts the file named, and why a file was refused. `model_mark` tells the models apart.
- A thread of its own writes the file, so no reply waits for it, and dropping the engine finishes the last write. A failed write is no failure of a reply. A later `end_reply` returns its error once, and nothing is written any more.
- Two processes can share a file. The last to write wins, and the replies that only the other had counted are lost from it.
- What the store holds changes the time of a cycle, and the time chooses the rows of the next one. So with the file or without it the same start of the random numbers can give another text, unless the request is [`repeatable`](speculation.md), as one whose client chose a seed is.
- The file has no text. It does tell which experts the replies used, and so roughly what kind of text they were.

Counted on eight recorded replies, each with a file of the other seven and with one-row passes: 185 experts read in the first 256 tokens instead of 1,092. With the experts of the prompt's last 64 tokens in the store it is 142 instead of 650 ([issue #131](https://github.com/ddonofrio/lwie/issues/131#issuecomment-8045465959)). [On the Mac mini](../../../benchmarks/results/qwen4-miss-cost/README.md) the first 256 tokens of a new process ran 6% to 12% faster on the four measured prompts, in two visits each, and the prompt took 0.11 to 0.17 s less. The file had seen only texts that answer other prompts. Its write took 0.3 to 0.6 ms, once 5.2 ms, and no longer holds up the reply.

`encode_from` lets a prompt pass keep an expert that it has already read into a room of its own: `begin` gives the slot, the pass converts the expert into it, and `publish` names it.

## An SSD that does not rest

A read takes 0.06 ms longer when no other came in the 0.3 ms before it, and a pass often waits for one missing expert. So [a thread](compute/src/expert_store/awake.rs) reads one page of the model every 100 µs while a pass runs and for 20 ms after it. The bytes go nowhere, and an engine without a request reads nothing. [Two replies with equal texts](../../../benchmarks/results/qwen4-miss-cost/README.md#small-reads-that-keep-the-ssd-awake) took 0.7% and 1.7% less time with such reads in a new process, and 0.7% and 0.4% in one whose store hardly misses. **Their known cost is energy.** The process uses [about 8% more by the system's counter](../../../benchmarks/results/qwen4-miss-cost/README.md#what-the-small-reads-cost-in-energy), some 0.4 J of the 108 J that the whole machine takes for a reply of 256 tokens, and the machine shows no clear change (+0.5 ± 0.6%). `engine::Settings::awake` sets the time between the reads, or none.

## Replacement

The default is `Recent`: the expert used longest ago leaves. A policy is a [`Replacement`](compute/src/expert_store/replacement.rs) and knows keys only. The [offline replay](routing.md) uses the same trait, so `routing::store::replacement` gives any of its policies to the store. `Fixed` runs in a replay only, because it gives no slot to an absent expert. `Switching` read the fewest experts of the policies that an engine can run, and waits for the [clean test](routing.md#policies) that its design needs.

## Giving memory back and taking it again

`release_chunk` frees the last chunk. The experts that replacement would take first leave, the others of that chunk move to their slots, and the memory returns to the system. A view that `expert()` gave keeps its chunk alive. The store keeps at least 256 slots.

`grow(slots)` takes memory until the store has that many slots, 10,240 at most, and returns the bytes added. The new slots are empty: nothing reads experts into them, the next ones that miss take them, and no expert leaves while a slot is free. A slot's number gives its chunk, so a last chunk with fewer than 32 slots is copied to a larger buffer before another follows it. Both exist for a moment, 53 MB at most, which the caller counts against the memory ceiling. A view of that chunk that `expert()` gave earlier keeps the old memory. The copy happens only when the store has a partial last chunk, so shrinking first by that chunk and growing back copies nothing. The buffers of `table()` and `chunks()` stay the same.

**When the size can change.** Every command that names the store has ended, none is being encoded, and no earlier view from `expert()` is used again. Otherwise a conversion could end in a chunk that the store no longer has. Both calls fail between `encode_staged` and `publish`. `grow` may come between `begin` and `encode_staged`, because slot numbers stay. `release_chunk` may not, because it moves experts.

With `Recent`, a store that shrank and grew reads what a store of its final size reads, from the load that fills its last slot on.

## The expert step

[`ExpertStep`](compute/src/expert_step/device.rs) takes the mixed rows of a block and adds the outputs of its experts into the streams. Journal entry [QWEN4-36](../../../.agents/investigations/qwen4-36.md). The device runs up to four dispatches, encoded before the routes are known:

1. `route` multiplies the router, chooses the best 8 experts of each row, the lower number first among equals, and looks their slots up in the table. It writes the size of the next two dispatches and a record for the host.
2. `step_in` multiplies gate and up of every expert, the shared one too.
3. `step_out` multiplies down and adds the rows, best expert first and the shared one last.
4. `step_resident` does the work of 2 and 3 in one dispatch, without the wait between them. The route decides: a block that misses no expert takes this one, and the other two then have no threadgroups.

It takes these times on the Mac mini, in milliseconds of 40 blocks:

| Rows | Every expert in memory | 8,866 slots | Host step, every expert in memory |
| ---: | ---: | ---: | ---: |
| 1 | 3.51 | 4.0 | 9.48 |
| 2 | 5.14 | | 7.98 |
| 4 | 7.15 | 9.4 | 10.33 |
| 8 | 10.18 | | 15.84 |
| 16 | 15.24 | | |

The first column has every form of [QWEN4-56](../../../.agents/investigations/qwen4-56.md). The other two were timed before those, in [QWEN4-36](../../../.agents/investigations/qwen4-36.md), on slightly other routes. The column of 8,866 slots includes the reads of the experts that miss, 1.4 in a pass of 1 row and 5.8 in one of 4.

`Options::sharing` divides the rows of a pass among threadgroups. From three rows on, a row goes into its streams once its last expert has ended. From five on, the router has threadgroups for each four rows, and up to eight rows it has 64 in all. On the M5 Pro this takes about 0.15 ms off a pass of 4 rows, 0.6 off one of 8 and 1.6 off one of 16, and changes no bit.

`Operands::output` says for each block whether the step adds a row into the four streams or writes it as it is for the next mix to add. Adding is as fast up to 8 rows.

`Options::chaining` sets which blocks take the single dispatch. `Resident`, the default, gives it to those that miss no expert, and `Never` keeps the two passes. A chained dispatch for the missing experts too was slower with many misses ([QWEN4-36](../../../.agents/investigations/qwen4-36.md)).

A missing expert is handled in one of two ways:

| Mechanism | What happens |
| --- | --- |
| `Spin` | The threadgroups of a missing expert wait in `step_in` for a memory cell while the others compute. The host follows the records, reads the expert into the staging memory and writes the cell. The threadgroups convert the expert into its slot, name it in the table and multiply. A block that misses nothing never waits for the host |
| `HostStep` | The host waits for each route. The resident experts run meanwhile, and the missing ones in a command that the host commits after the read |

Both ways take `Options::conversion`. `First` is the default and does what the table says. A row then has the same bits whether its experts were in memory or not, whichever way its block took. With `Later`, the threadgroups multiply with the bytes as the file has them, and more threadgroups convert the expert beside down. That is no faster here and rounds in another way.

While a kernel runs, a plain pointer can read old bytes after the host has rewritten them. On the M5 Pro that happened in more than 98% of the vectors of the load test. So the kernels read the staging memory only through the same memory scope as the cell.

`Spin` needs a memory scope that Metal's public headers leave out. So a new step first checks that a running kernel sees what the host writes, and takes `HostStep` if it does not. `mechanism` and `reason` tell which one and why. A wait that reaches its bound loses the whole pass. `Finished::stalled` says so, and the caller runs the pass again with `HostStep`, from the state and the streams of before the pass: the kernels of the other stages have run on wrong rows.

```text
chain = begin(pass, mechanism)
for each block: encode(chain, store, block, matrices, operands)   a barrier before and after
finished = finish(chain, store)
```

`Options::guesses` lets the route also write what a read-ahead needs, and is off by default. Then the kernels have none of that code. Nothing reads ahead yet, which is [issue #107](https://github.com/ddonofrio/lwie/issues/107).

| `Guesses` | For each row |
| --- | --- |
| `SameBlock` | The best expert that is neither in the store nor used by the pass, its score, and the score of the last expert that the row uses |
| `Both` | Also the best 8 experts of the next block's router on the same row, with their scores. The host sums their weights over the rows and leaves out those in the store. This reads the router of the next block, 2.1 MB, which `Matrices::with_next` names |

`chain.command()` takes the rest of the pass. The caller never calls `serve`, because the step does. The router and the three matrices of the shared expert stay in the order of the file: `prepare` of the [dense products](dense-products.md) must not get them.

## Counters

`counters()` gives the experts routed, read and replaced, the loads that waited, the bytes read and the added time of the reads. `serve` also returns the time of each read, and the total with the conversion apart. The first fill is not counted.

## Commands

From the [compute library](compute/README.md):

```sh
cargo run --release --locked --example expert_store -- replay CODE-1 PROSE-1 CODE-2 PROSE-2 --prompts 125,90,120,103 --earlier 2
cargo run --release --locked --example expert_store -- time MODEL-00001-of-00002.gguf
cargo run --release --locked --example expert_store -- reads MODEL-00001-of-00002.gguf
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf expert-store
```

`replay` takes [recorded routes](routing.md#input) and fails if the store reads another number of experts than the replay counts. It runs on any machine. `time` fills the store and times loads that miss 1, 2, 4 and 8 experts, on an idle Mac with Splash and `lwied` stopped. `reads` compares ways to divide a request, each on the same experts. The stage check brings the experts of a real prompt into a store of 1,024 slots and compares every slot with the scalar arrangement.
