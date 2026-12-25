# The n-gram embedding

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

Before block 1 every token adds an embedding that depends on itself and the two tokens before it. It is built from 16 rows of a table of 160,003,584 rows, 11.0 GiB in the second file, which stays on the SSD. This note belongs to [issue #85](https://github.com/ddonofrio/lwie/issues/85) and the investigation [QWEN4-37](../../../.agents/investigations/qwen4-37.md). [The reference](compute/REFERENCE.md) has the formulas.

On the Mac mini the stage takes 0.17 ms for 4 rows and 0.20 ms for 8. A fetch takes 0.08 to 0.14 ms for 4 new tokens of a reply.

## The rows

A row is 128 values in IQ4_NL, 72 bytes. The last two tokens choose eight rows and the last three choose eight more, so rows come and go in groups of eight. [The store](compute/src/ngram/store.rs) keeps groups: 576 bytes of rows and 12 of index. A set has eight groups, and in a full set the group unused for longest leaves.

The size of the cache is a setting of the [memory plan](compute/README.md#memory-plan), 32 MiB today. That is 57,056 groups, the ones of 28,528 new tokens.

A fetch copies the groups that the cache holds. Several threads read the absent ones, one row at a time, because the rows of a group lie anywhere in the table. A group that a pass needs twice is read once. A failed read stops the other threads, and the cache stays as it was.

`Window` names the tokens that a row depends on. A window comes from the one of the token before, so a tree needs no list of ancestors.

## The kernels

| Step | Work | Waits for |
| --- | --- | --- |
| `decode` | Unpacks the rows of each token | The fetch |
| `products` | The key and value products, 42 MB of BF16 read once for up to 16 rows | `decode` |
| `gate` | For each stream, the gate and a scale | `products`, and the streams after block 0 |
| `add` | The gated values, the four taps and their sum into the streams | `gate` |

The first two read no stream, so they can run beside block 0. They already read memory at about 290 GB/s, so that should gain little. Only two steps stand between block 0 and block 1.

**The history is a quarter of the size.** The convolution reads the gated row of each stream, divided by its root mean square. The four gated rows of a token are the same value row times four gates. So `v·g / rms(v·g)` is `v` times one number for each stream, and the norm's weights are the same for the four taps. A token keeps its value row and eight numbers, 8,224 bytes. The taps are F16 in the file, and the kernel reads them as they are.

**A commit moves no bytes.** [The history](compute/src/ngram/history.rs) gives each row of a pass a free slot and tells the kernel the four slots that its taps read: its own, and those 3, 6 and 9 tokens before along its own branch. The kept rows stay in their slots. The slots are written to memory that the kernels read, so a command can be encoded before its rows are chosen.

## Results

M5 Pro, 2026-12-24. [QWEN4-37](../../../.agents/investigations/qwen4-37.md) has every arm and the limits.

**The kernels.** Median device time in µs, in two runs.

| Rows | Whole stage | `decode` and `products` | `gate` and `add` |
| ---: | ---: | ---: | ---: |
| 1 | 164, 158 | 149, 145 | 10 |
| 2 | 164, 161 | 148, 145 | 10 |
| 4 | 168, 166 | 151, 146 | 10 |
| 8 | 203, 202 | 186, 184 | 10 |
| 16 | 384, 382 | 366, 365 | 10 |

**The cache.** Share of the rows of a reply found, with every token accepted. The first four are recorded replies of 4,096 or 8,192 tokens. The last is a prompt of 99,863 tokens of Rust code whose last 8,192 stand for a reply.

| Text | 2 MiB | 8 MiB | 32 MiB | 208,683,008 bytes |
| --- | ---: | ---: | ---: | ---: |
| Code 1 | 24.6% | 29.3% | 29.4% | 29.4% |
| Prose 1 | 24.5% | 30.2% | 30.7% | 30.7% |
| Code 2 | 35.2% | 41.7% | 43.5% | 43.6% |
| Prose 2 | 33.7% | 36.9% | 38.3% | 38.3% |
| 100K of code | 46.7% | 64.6% | 72.8% | 74.9% |

The step from 32 MiB to 208,683,008 bytes saves 6 µs in a fetch for 4 tokens on the 100K text and nothing on the replies. It costs 103 experts.

**The fetch.** With 32 MiB, a fetch in a recorded reply takes these times in µs.

| New tokens | Median | 95th percentile |
| ---: | ---: | ---: |
| 1 | 78 to 84 | about 120 |
| 4 | 126 to 138 | 180 to 191 |
| 8 | 174 to 193 | 240 to 253 |

A refused guess of 7 tokens costs 185 to 192 µs. With every row absent, 48 readers took 178 to 215 µs for 4 tokens and 407 to 476 for 16. While four other threads read experts without a pause, those became 349 and 596.

**A fetch can hold a pass.** The rows are known only after the draft, so a verify command that waits for them starts 0.13 to 0.19 ms late. A way out, not measured: commit the embedding and block 0 as their own command right after the tree, fetch meanwhile, and commit this stage and the other blocks as the next command.

## Check

[The tests](compute/tests/ngram.rs) compare the row numbers and the fetched bytes with the reference and the file. On Apple silicon they compare the streams with the reference for single rows, chains and trees. On the real model run, from the [compute library](compute/README.md),

```sh
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf ngram
```

## Measure

```sh
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf reads
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf reads-busy
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf chunks 15
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf texts CODING 1033 PROSE 812
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf refused REFUSED CODING PROSE
cargo run --release --locked --example ngram_times -- MODEL-00001-of-00002.gguf kernels
```

- `reads` times a fetch with every row absent, for each way of reading. `reads-busy` does the same while four threads read experts from the first file without a pause, which is more than a reply asks for. `chunks` times fetches for 1 to 16 and for 2,048 new tokens, with some GB of memory in use, and counts the bytes from the disk. Rows that macOS still holds in memory would come faster and leave no count.
- `texts` replays recorded texts and gives the rows found and the time of a fetch, for six cache sizes. Each folder has a `sequences.txt` as [the reference records](compute/REFERENCE.md#records), and the number is its prompt tokens. Every token counts as accepted.
- `refused` counts the rows of refused guesses. The first folder holds sequences that leave one of the texts with the tokens that a draft proposed, as [the routing note](routing.md#input) describes. Each one is fetched as one pass where it leaves its text.
- `kernels` gives the device time of the stage and of its two halves.
