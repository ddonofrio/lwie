# Hold each block of the Qwen4 engine to a limit of its own

The review of [PR 163](https://github.com/ddonofrio/lwie/pull/163) accepted an error of 2e-2 for the rows of the small model, on condition that a later test compares block by block. Rounding to BF16 in one block goes through all blocks after it, so the limit of a whole pass has to be wide.

## Decisions

- **The reference starts each block from the engine's own streams.** A reference that rounds like the engine was the other idea. Two such references that differ only in the last bit part by up to 5.7e-3, so it would only have halved the noise.
- **The test compares what a block adds, and not the streams after it.** A stream passes on most of its size unchanged, which would hide an error.
- **`Engine::trace` copies the streams between two blocks.** It is off unless a caller asks for it, and an engine without it encodes the same dispatches as before.
- **The whole passes keep their check at the wide limit.** It covers what no single block shows, such as a block that reads the wrong rows of the one before.

## Validation and open work

In the CPU emulation of Metal, blocks differ by 2.5e-3 to 5.8e-3 in passes of 1, 2, 4, 8 and 14 rows, and the final mix by up to 1.7e-3. The limits are 8e-3 and 3e-3. A sum of the experts that is 2% too large passes the old comparison, with 1.3e-2 at most, and fails the new one with 2.0e-2 in its first block.

The errors on the M5 Pro and on GitHub's Mac are open until the test runs there. `tests/prompt.rs` still compares whole prompts only.
