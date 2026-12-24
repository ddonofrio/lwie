# The n-gram embedding

Before block 1 every token adds an embedding that depends on itself and the two tokens before it. It is built from 16 rows of a table of 160,003,584 rows, 11.0 GiB in the second file, which stays on the SSD. This note belongs to [issue #85](https://github.com/ddonofrio/lwie/issues/85) and the investigation [QWEN4-37](../../../.agents/investigations/qwen4-37.md). [The reference](compute/REFERENCE.md) has the formulas.

**There are no measurements yet.** They need the Mac mini.

## The rows

A row is 128 values in IQ4_NL, 72 bytes. The last two tokens choose eight rows and the last three choose eight more, so rows come and go in groups of eight. [The store](compute/src/ngram/store.rs) keeps groups: 576 bytes of rows and 12 of index. A set has eight groups, and in a full set the group unused for longest leaves.

The size of the cache is a setting of the [memory plan](compute/README.md#memory-plan), 208,683,008 bytes today. That is 354,896 groups, the ones of 177,448 new tokens, so a context of 131,072 tokens fits whole.

A fetch copies the groups that the cache holds. Several threads read the absent ones, one row at a time, because the rows of a group lie anywhere in the table. A group that a pass needs twice is read once. A failed read stops the other threads, and the cache stays as it was.

`Window` names the tokens that a row depends on. A window comes from the one of the token before, so a tree needs no list of ancestors.

## The kernels

| Step | Work | Waits for |
| --- | --- | --- |
| `decode` | Unpacks the rows of each token | The fetch |
| `products` | The key and value products, 42 MB of BF16 read once for up to 16 rows | `decode` |
| `gate` | For each stream, the gate and a scale | `products`, and the streams after block 0 |
| `add` | The gated values, the four taps and their sum into the streams | `gate` |

The first two read no stream, so they can run beside block 0. Only two steps stand between block 0 and block 1.

**The history is a quarter of the size.** The convolution reads the gated row of each stream, divided by its root mean square. The four gated rows of a token are the same value row times four gates. So `v·g / rms(v·g)` is `v` times one number for each stream, and the norm's weights are the same for the four taps. A token keeps its value row and eight numbers, 8,224 bytes. The taps are F16 in the file, and the kernel reads them as they are.

**A commit moves no bytes.** [The history](compute/src/ngram/history.rs) gives each row of a pass a free slot and tells the kernel the four slots that its taps read: its own, and those 3, 6 and 9 tokens before along its own branch. The kept rows stay in their slots. The slots are written to memory that the kernels read, so a command can be encoded before its rows are chosen.

## Check

[The tests](compute/tests/ngram.rs) compare the row numbers and the fetched bytes with the reference and the file. On Apple silicon they compare the streams with the reference for single rows, chains and trees. On the real model run, from the [compute library](compute/README.md),

```sh
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf ngram
```

## Measure

```sh
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf reads
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf reads-busy
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf texts CODING 1033 PROSE 812
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf refused REFUSED CODING PROSE
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf kernels
```

- `reads` times a fetch with every row absent, for each way of reading. `reads-busy` does the same while four threads read experts from the first file without a pause, which is more than a reply asks for.
- `texts` replays recorded texts and gives the rows found and the time of a fetch, for four cache sizes. Each folder has a `sequences.txt` as [the reference records](compute/REFERENCE.md#records), and the number is its prompt tokens. Every token counts as accepted.
- `refused` counts the rows of refused guesses. The first folder holds sequences that leave one of the texts with the tokens that a draft proposed, as [the routing note](routing.md#input) describes. Each one is fetched as one pass where it leaves its text.
- `kernels` gives the device time of the stage and of its two halves.
