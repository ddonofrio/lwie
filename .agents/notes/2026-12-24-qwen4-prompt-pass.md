# Build the prompt pass of Qwen4

[Issue #91](https://github.com/ddonofrio/lwie/issues/91) asks for a pass that reads a prompt in groups of wide chunks. [QWEN4-43](../investigations/qwen4-43.md) holds the hypothesis and the protocol.

## Choices

- **Absent experts run from the memory they were read into.** The issue puts them into slots borrowed from the store. A slot needs the order `tiles`, so each expert would be written once more before it is used once. The kernels of the prompt decode a matrix once for up to 64 rows, so they can read the order of the file at no visible cost. The memory still comes out of the store.
- **The experts of a block run in parts.** The first part has the experts of the store and those already read. Each later one has as many as a room holds, and the host fills the next room while the device computes.
- **The last block stores its keys and values and stops**, because nothing reads its rows. A pass that has to score its rows runs it whole.

## Validation and open work

Nothing has run on the device yet.
