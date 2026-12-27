# Build the prompt pass of Qwen4

[Issue #91](https://github.com/ddonofrio/lwie/issues/91) asks for a pass that reads a prompt in groups of wide chunks. [QWEN4-43](../investigations/qwen4-43.md) holds the hypothesis and the protocol.

## Choices

- **Absent experts run from the memory they were read into.** The issue puts them into slots borrowed from the store. A slot needs the order `tiles`, so each expert would be written once more before it is used once. The kernels of the prompt decode a matrix once for up to 64 rows, so they can read the order of the file at no visible cost. The memory still comes out of the store.
- **The experts of a block run in parts, in the order of their numbers.** Each part ends with the last expert of a room, and the host fills the next room while the device computes. A first form ran the whole store first. Its sums then followed the state of the store, and 73% of the captured values of the small model changed their last bits between an empty and a used store. The thread of [issue #94](https://github.com/ddonofrio/lwie/issues/94) found it by reading. `no_bit_depends_on_the_store_or_on_the_time_of_a_read` guards the order. One sum at the end for every group would need the outputs of four chunks at once, 400 MB more.
- **The last block stores its keys and values and stops**, because nothing reads its rows. A pass that has to score its rows runs it whole.

- **A list of blocks is gathered, not masked.** Past 2,051 tokens each row reads 512 blocks of its own. Scores for the whole history with a mask would need no gather, but their cost grows with the context. At twice the attended tokens they already cost twice the products. This arm was not built.
- **N-gram rows are read in the order of the file.** Rows in one block of 4,096 bytes then cost one read. `Reads::sorted` keeps the other order for the measurement.
- **Priming takes the experts from the rooms.** It first read them again from the SSD. [The count of issue 131](https://github.com/ddonofrio/lwie/issues/131#issuecomment-8045465959) found that those reads are about as many as they save. So the last group now waits for the routes of each block, and converts what the last tokens use before the room is filled again. Only experts of earlier blocks leave, so no list of slots that a command already has goes stale. The second read stays as `hand_over: false`, the control, and for experts that find no slot. The host waits once a block for this, and QWEN4-43 has to show that this costs less than the reads.

- **The window of the draft is lent, not added.** The captured rows leave the pass, so the store grows back without their bytes until the next one.
- **A failed read waits.** The helper threads hold commands that the pass sent them. After an error they first tell the pass to stop and then wait for all of those, because the store takes their memory back. Two tests fail a read and a fetch at each place.
- **It brings the engine's long contexts with it.** The pass needs the choice of blocks and the store that gives up memory, so this change holds the engine part of [issue #92](https://github.com/ddonofrio/lwie/issues/92) with its tests. Without it the engine refuses a context past 2,051 tokens. The fidelity and the times at long contexts stay open there.
- **Addresses without a residency set.** The virtual GPU of GitHub's Mac gives none. There every dispatch names the buffers whose address was taken. The Mac mini has the set and does nothing more.

## Validation

The device tests pass on the Mac mini, and no time has been measured there. Before that, the device code ran on Linux in an emulator that compiles the Metal source as C++ and replaces the bridge. It checks results, missing barriers and missing waits. It says nothing about speed and does not replace the Mac.

On the small made model of four blocks, 150 tokens in chunks of 64 leave rows, scores and captured rows within 1.1% (root mean square) of the scalar reference, and plain steps after the prompt go on within 0.8% of plain steps from the start. The comparison leaves out tokens whose eighth and ninth expert score within 2% of the best, because rounding decides those on every route. The test passes too when commands run late and when the dispatches between two barriers run in reverse.

Past 2,051 tokens the attention of a chunk agrees with that of the steps within 0.3%, with the same keys, values and lists of blocks. In a whole pass of 2,110 tokens the median row of the small model is within 1%, but a few rows are 13% to 24% away. Rounding swaps up to three of their 512 blocks whose scores nearly tie, and one of them then uses another expert. Of the 27 rows that choose and have a clear choice of experts, 2 are over the limit of 2%, and the test allows a fifth. `every_source_compiles` gives the kernels to any Metal compiler, also on a machine without the matrix units.

## Open work

The stage checks, the fidelity gate and every time in [QWEN4-43](../investigations/qwen4-43.md) need the Mac mini.
