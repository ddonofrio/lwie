# QWEN4-37 · Do the n-gram rows arrive before the pass that needs them, and how large a cache do they need?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, n-gram stage on Apple M5 Pro, the four replies recorded for QWEN4-14 and one long text of code · **Opened.** 2026-12-24

## Reason

[Issue #85](https://github.com/ddonofrio/lwie/issues/85) builds the n-gram stage of the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). A token needs 16 rows of a table of 11 GiB on the SSD, and the host fetches them between the draft and the verify command.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The status record of the maintainer's Splash launch shows 57% of rows found in its cache of 208,683,008 bytes while generating (issue #41) |
| Mechanism | Two or three tokens choose eight rows together, so a cache by groups of eight answers the same questions with fewer look-ups. A group takes 588 bytes with its index, so that size holds 354,896 groups, those of 177,448 new tokens. A context of 131,072 tokens cannot fill it. Competing explanation for the 57%: the misses are n-grams that never occurred before, which no size avoids |
| Prediction | On the recorded texts the share found is the same from 32 MiB to 208,683,008 bytes. A fetch for 4 new tokens with every row absent takes less than 0.5 ms with 16 readers |
| Limit of the gain | Each 1,703,936 bytes that the cache gives back hold one more expert |
| Control | For reads: 8, 16, 32, 48 and 64 threads, the bytes of the row alone, blocks of 4,096 and 16,384 bytes, and the system's file cache |
| Inputs | Random tokens for the reads. For the cache, the four long texts recorded for [QWEN4-14](qwen4-14.md), and prompts of 31,863 and 99,863 tokens of Rust code |
| Invariants | Row numbers equal the reference's. The streams after the stage stay within 1e-5 of the reference, in single rows and in chains |
| Falsifier | A larger cache finds more rows on the recorded texts. Or a fetch takes so long that the verify command would wait for it |
| Measurement | [The example](../../modules/apple-m5-pro/qwen4/compute/examples/ngram_times/main.rs). Arms take turns in mirrored order. Median, 95th percentile and largest value |
| Decision | The fastest way to read becomes the default. A smaller cache goes to the memory plan if it finds as many rows |

## Results

Mac mini, M5 Pro, 2026-12-24, 19:31 to 19:38 in Madrid, at commits 96b7ab2 and 54dc766. No other engine ran. Swap went from 1,286 to 1,278 MB.

**Correctness.** The seven tests pass on the device. On the real model, passes of 1 and 16 rows differ from the reference by at most 3.5e-6 over 237,568 values.

**Cold fetch.** Median µs with every row absent, blocks of 4,096 bytes, around the file cache. Two runs.

| New tokens | 8 readers | 16 | 32 | 48 | 64 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 117, 105 | 116, 101 | 118, 103 | 115, 108 | 118, 104 |
| 4 | 255, 198 | 202, 170 | 203, 173 | 215, 178 | 209, 176 |
| 8 | 429, 324 | 317, 262 | 304, 257 | 306, 260 | 310, 270 |
| 16 | 767, 580 | 541, 426 | 493, 413 | 476, 407 | 486, 414 |
| 2,048 | 78,968, 64,850 | 50,946, 43,191 | 43,443, 38,701 | 40,403, 36,146 | 38,520, 35,626 |

Two earlier runs had 16 and 32 readers only. For 4 tokens they gave 470 and 409, then 224 and 219. The first of them was 1.6 to 2.7 times slower than the second throughout, and the cause is unknown.

**These times do not repeat for long fetches.** On 2026-12-25 a fetch for 2,048 new tokens took 152 to 154 ms with 48 readers and 143 to 144 with 96, and every byte came from the disk ([QWEN4-88](qwen4-88.md)). The table above has 36 to 40 ms, which would be 800,000 reads a second. macOS probably still held those rows in memory. Fetches for few tokens may be too low for the same reason and were not timed again.

**Beside four threads that read experts at 6.8 GB/s.** Median µs, one run.

| New tokens | 8 readers | 16 | 32 | 48 | 64 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 251 | 256 | 249 | 264 | 266 |
| 4 | 456 | 354 | 354 | 349 | 354 |
| 8 | 740 | 520 | 427 | 433 | 416 |
| 16 | 1,296 | 861 | 668 | 596 | 605 |
| 2,048 | 150,586 | 82,721 | 54,102 | 45,681 | 40,373 |

**Other ways to read.** The bytes of the row alone, blocks of 16,384 bytes and the system's file cache were slower when cold in every run, by about 15% to 25%.

**The cache.** [The note](../../modules/apple-m5-pro/qwen4/ngram.md#results) has the shares. From 32 MiB to 208,683,008 bytes the replies gain at most 0.1 points and their prompts at most 0.4. The 100K text gains 2.1 points, 6 µs in a fetch for 4 tokens. On that text 8 MiB costs 21 µs more than 32 MiB and would free 15 more experts, so it is about even and was not taken.

**Refused guesses.** 80 guesses of 7 tokens found 15% to 25% of their rows and took a median of 185 to 192 µs.

**The kernels.** 0.16 ms for a row, 0.17 for 4, 0.20 for 8 and 0.38 for 16. The note has the two halves.

**Reading of it**

- Both predictions held on the replies. The size stops mattering at 32 MiB, and 4 absent tokens took 170 to 470 µs with 16 readers.
- 48 readers became the default. They are level with 16 and 32 up to 8 tokens, 10% faster than 32 at 16 tokens beside expert reads, and 7% to 16% faster on chunks of a prompt. 64 are faster still on those chunks, by 1% to 12%, and level elsewhere, so a prompt can ask for more.
- The plan gives the cache 32 MiB. The 175,128,576 bytes make room for 103 more experts at 131,072 tokens, and wherever bytes limit the store. At an empty context the limit of 8,866 slots decides until [issue #108](https://github.com/ddonofrio/lwie/issues/108).
- The falsifier about time is met in part. A fetch of 0.13 to 0.19 ms falls between the draft and the verify command, so a command that holds the whole pass waits for it. Issues [#87](https://github.com/ddonofrio/lwie/issues/87) and [#88](https://github.com/ddonofrio/lwie/issues/88) time one command against two.

**Limits**

- The four replies come to about 29,000 tokens, which nearly fit in 32 MiB. Only the 100K text tests the size beyond that, and its end is a file and not a reply of the model.
- The replay accepts every token. Refused guesses were measured apart, on one of the texts.
- The 57% of Splash was not reproduced. Its text and its refused guesses are not known here.
- The gain of 103 experts was not measured.

## Evidence

- Code: [the store](../../modules/apple-m5-pro/qwen4/compute/src/ngram/store.rs), [the history](../../modules/apple-m5-pro/qwen4/compute/src/ngram/history.rs) and [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/ngram/ngram.metal)
- [Tests](../../modules/apple-m5-pro/qwen4/compute/tests/ngram.rs) and [the check on the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/ngram.rs)
- [Explanation](../../modules/apple-m5-pro/qwen4/ngram.md)
- Raw output: `~/lwie-ngram-results` on the Mac mini
- **Missing.** A fetch inside a real reply, and the wait that it causes.

## History

- 2026-12-24 · Opened with the code and its tests. No measurement yet.
- 2026-12-24 · Measured. 48 readers and a cache of 32 MiB became the defaults.
- 2026-12-25 · Corrected. The times of long cold fetches do not repeat with the bytes counted.

## Next step

Time fetches for 1 to 16 new tokens again, with the bytes from the disk counted as `ngram_times chunks` does.

Time the pass with block 0 in its own command, committed before the fetch, against one command that waits for the rows. Issues #87 and #88 do it. Check the share of rows found on a real long reply once the engine generates.

When the Mac mini is free, replay the five texts with 16 and 24 MiB, which `texts` now includes: each 8 MiB less is room for about five experts. Repeat `reads` on another day before these times enter a comparison with Splash, because one run was slow without a known cause.
