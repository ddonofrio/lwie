# Build the Qwen4 expert store

[Issue #83](https://github.com/ddonofrio/lwie/issues/83) asked for the store of the routed experts: their slots, a table that the routing kernel reads, the reads from the SSD, replacement behind an interface, and a way to give memory back. [Its guide](../../modules/apple-m5-pro/qwen4/expert-store.md) describes the result.

The account of the store, its reads and its device memory are apart, so the first two are tested on any machine. The account is compared with the [offline replay](../../modules/apple-m5-pro/qwen4/routing.md) over synthetic routes. Both use one trait for replacement, so the policies of the replay run in the store as they are. The replay's trait now also names the experts that leave.

## Choices

- **Chunks and addresses.** Slots lie in separate buffers of 32, because the store has to give memory back. A kernel finds one through a buffer of device addresses. The expert kernels of [the expert pass](../../modules/apple-m5-pro/qwen4/expert-pass.md) address one buffer, so issue #84 has to change how they reach a slot.
- **Whole pages.** Each span of an expert is read from the page where it starts to the page where it ends, into pages of memory. An uncached read copies nothing only then, as Splash notes (`runtime/model/ExpertStore.cpp:654` at `4250b866`).
- **Conversion.** The kernels of the expert pass convert each expert with views of one slot, so their source did not change.

`Switching` walks most of its order at each eviction. In the unoptimized test build a load took it several milliseconds. It needs another way to find the expert that leaves before an engine uses it.

## Validation and open work

The store gives memory back and does not grow again. [Issue #92](https://github.com/ddonofrio/lwie/issues/92) has to add that for a short conversation after a long one.

The tests of the account and of the reads pass on Linux. The device part type-checks there, and its test needs a Mac. [QWEN4-35](../investigations/qwen4-35.md) holds the measurements on the Mac mini.
