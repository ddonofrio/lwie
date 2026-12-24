# Build the Qwen4 expert store

[Issue #83](https://github.com/ddonofrio/lwie/issues/83) asked for the store of the routed experts: their slots, a table that the routing kernel reads, the reads from the SSD, replacement behind an interface, and a way to give memory back. [Its guide](../../modules/apple-m5-pro/qwen4/expert-store.md) describes the result.

The account of the store, its reads and its device memory are apart, so the first two are tested on any machine. The account is compared with the [offline replay](../../modules/apple-m5-pro/qwen4/routing.md) over synthetic routes. Both use one trait for replacement, so the policies of the replay run in the store as they are. The replay's trait now also names the experts that leave.

## Choices

- **Chunks and addresses.** Slots lie in separate buffers of 32, because the store has to give memory back. A kernel finds one through a buffer of device addresses. The expert kernels of [the expert pass](../../modules/apple-m5-pro/qwen4/expert-pass.md) address one buffer, so issue #84 has to change how they reach a slot.
- **Whole pages.** Each span of an expert is read from the page where it starts to the page where it ends, into pages of memory. An uncached read copies nothing only then, as Splash notes (`runtime/model/ExpertStore.cpp:654` at `4250b866`).
- **Conversion.** The kernels of the expert pass convert each expert with views of one slot, so their source did not change.

- **Switching.** It used to search most of its order at each eviction. It now keeps, for each of its two sides, the experts of the store that the side does not hold. On four synthetic replays it reads the same experts as before in every part, and an optimized build takes 6 to 33 µs a load on a cloud machine, where it took 21 to 290.
- **Errors.** A task of the reader threads that panics becomes an error of its read. The review found that the caller would have waited for ever.
- **Residency.** Only a residency set keeps memory resident for a kernel that reads an address. The virtual GPU of GitHub's Mac gives no set, so there each dispatch names the buffers whose address was taken. With a set a dispatch does nothing more.

- **Growth.** The design asked for a store that also takes memory again, because prompt processing ([issue #91](https://github.com/ddonofrio/lwie/issues/91)) borrows slots and long contexts ([issue #92](https://github.com/ddonofrio/lwie/issues/92)) return them. `grow` takes the final number of slots, not a number of chunks, so the store can return to a plan whose last chunk is partial. It fills no slot, because the caller knows better which experts come next. The review found that a conversion encoded before the store changes its size would end in memory that the store no longer has. Both calls now fail until such experts are published.

## Validation and open work

The tests of the account and of the reads pass on Linux. The device test, with the growth of the store, passes on the CI's Mac at `ebc1140`: a kernel finds every expert through the table, with the bytes of the scalar arrangement. On the Mac mini the stage check finds no wrong byte in 40 blocks of the real model, and the store reads what the replay counts on recorded routes. The first comparison of the read settings was void, because each arm read other experts. [QWEN4-35](../investigations/qwen4-35.md) holds the results and the paired comparison that replaced it: whole spans with 8 threads read 5% to 6% faster than the 512 KiB pieces of Splash, and are the default.
