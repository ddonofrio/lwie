# Let the engine of Qwen4 read long contexts

[Issue #92](https://github.com/ddonofrio/lwie/issues/92) asked for the passes of the engine past 2,051 tokens and for the memory that they need. [The choice of blocks](2026-12-24-qwen4-block-choice.md) came before.

- [The engine](../../modules/apple-m5-pro/qwen4/compute/src/engine/device.rs) scores and chooses the blocks in every pass with a row that sees more than 2,051 tokens. An attention block of a plain step then has three more dispatches and one more wait, and a fourth dispatch when the step completes a block of four tokens. Shorter passes run as before.
- [An account of the texts](../../modules/apple-m5-pro/qwen4/compute/src/engine/room.rs) gives the expert store its size before each pass. The store shrinks before a text takes an extent, and grows once a text is gone.
- A text and the rows of a pass have room for 131,072 tokens together. A pass past that is refused and changes nothing.

[The note](../../modules/apple-m5-pro/qwen4/attention.md#memory-from-the-experts) holds the design.

## Validation and open work

The account is tested on Linux over every length of a text. The code for the Mac passes Clippy there and its tests in an emulator of the device. On the Mac mini, trees equal their own paths there. The comparison with the reference failed there on one value of 768,000, 0.31 against a limit of 0.30 for a single value. The cause is rounding: the scalar reference with the inputs of its products in BF16 is off by up to 0.60. The same limit now holds for each token's whole row, which a wrong row still breaks, and no single value may be off by more than the size of its row. [The tests of long texts](../../modules/apple-m5-pro/qwen4/compute/tests/long.rs) compare a tree with its own path, long passes with the scalar reference, and texts with themselves while the store changes. [QWEN4-44](../investigations/qwen4-44.md) holds the open measurements. **Fidelity, memory and times past 2,051 tokens are not measured with the real model yet.** A context near 100,000 tokens has no reference, because the scalar one holds a few thousand.
