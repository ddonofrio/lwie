# Hold each block of the Qwen4 engine to a limit of its own

The review of [PR 163](https://github.com/ddonofrio/lwie/pull/163) accepted an error of 2e-2 for the rows of the small model, on condition that a later test compares block by block. Rounding to BF16 in one block goes through all blocks after it, so the limit of a whole pass has to be wide.

## Decisions

- **The reference starts each block from the engine's own streams.** A reference that rounds like the engine was the other idea. Two such references that differ only in the last bit part by up to 5.7e-3, so it would only have halved the noise.
- **The test compares what a block adds, and not the streams after it.** A stream passes on most of its size unchanged, which would hide an error.
- **`Engine::trace` copies the streams between two blocks.** It is off unless a caller asks for it, and an engine without it encodes the same dispatches as before.
- **The whole passes keep their check at the wide limit.** It covers what no single block shows, such as a block that reads the wrong rows of the one before.

## Validation and open work

In passes of 1, 2, 4, 8 and 14 rows, blocks differ by 2.5e-3 to 5.9e-3 on the M5 Pro and by 2.5e-3 to 5.8e-3 in the CPU emulation of Metal, and the final mix by up to 1.7e-3 on both. The limits are 9e-3, one and a half times the worst device, and 3e-3. A sum of the experts that is 2% too large passes the old comparison, with 1.3e-2 at most, and fails the new one with 2.0e-2 in its first block.

GitHub's Mac passed with a block limit of 8e-3. Its log has no figures of a test that passes, so its own error is not known more closely.

The run on the M5 Pro also showed that the memory check of this test failed on `main`. Its constant for the lists of chosen blocks was from before #179, which made them hold 512 rows in place of 64. Only a GPU with the matrix units holds enough memory to show it, so GitHub's Mac passed.

`tests/prompt.rs` still compares whole prompts only.
