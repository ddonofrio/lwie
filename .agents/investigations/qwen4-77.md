# QWEN4-77 · What do the router and the sort of the routes cost a Qwen4 prompt?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #173](https://github.com/ddonofrio/lwie/issues/173). [The split of a prompt by stage](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8062392537) gives the router 148 ms and the sort of the routes 98 ms of the 2,690 ms to the first token at 4,000 tokens, although both are about 1% of the operations.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Router 1.9 ms and sort 1.26 ms for each chunk and block |
| Mechanism, sort | It runs on one threadgroup, and each of its 256 threads reads all 16,384 routes twice. On 32 groups a thread reads 512 of them twice, and a group has eight experts in place of 256 |
| Mechanism, router | A SIMD group reads 64 KB of rows and 8 KB of weights for 16,384 products. A tile of 64 rows by 32 experts reads each value once for many products, so the units compute in place of waiting for memory. Competing explanation: the ALUs are at their rate for FP32, and then `router_blocks` wins nothing and the matrix units do |
| Prediction | The sort falls from 98 ms to under 10, and the router from 148 to 25 to 50, at 4,000 tokens |
| Control | The present kernels in the same process, twice (`best` and `again`) |
| Inputs | `long.txt` of [QWEN4-43](qwen4-43.md), 4,000 and 32,000 tokens |
| Invariants | The sort and the lists of tiles change no bit. The router sums in FP32 as before. Its experts are those of sums in f64 as often as with the present kernel, and the fidelity gate passes |
| Falsifier | The whole prompt gains less than the spread between `best` and `again` |
| Decision | A form joins `Forms::BEST` if the whole prompt gains at both lengths. Of the routers the fastest one does |

**How the router stays exact.** The matrix units take no FP32. Splash splits each weight into three BF16 values that add up to it, and multiplies them by rows in BF16 (`runtime/metal/kernels/shared/gguf_float.metal:219-226` at `4250b866`). LWIE's router reads its rows in FP32, on the decode path too, so rounding them would change the experts of a prompt. The new form splits a weight and a row value into two FP16 values each, exact to 2^-24 of the value, and multiplies three of the four pairs. The pair of both small parts is below the rounding of FP32. So it costs the three products of Splash's form and also keeps the rows. Powers of two bring the largest weight and the largest possible row value under the limit of FP16, so nothing overflows.

## Evidence

**On the Mac mini**, commit `27aae5c5`, 2026-12-25, 10:51 to 10:58. Time to the first token in ms, all arms in one process, visits in mirrored order:

| Arm | 4,000 tokens, 4 visits | 32,000 tokens, 2 visits |
| --- | ---: | ---: |
| `best`, all forms off then | 2,694.5 | 23,267.8 |
| `again`, the same | 2,692.9 | - |
| `+sort` | 2,622.3 | - |
| `+router` | 2,626.4 | - |
| `+router_apart` | 2,639.0 | - |
| `+lists` | 2,693.9 | - |
| `+sort+router` | 2,553.4 | - |
| `+sort+router+lists` | 2,554.9 | 22,028.3 |

| Stage at 4,000 tokens, ms | Before | With the form |
| --- | ---: | ---: |
| Sort, `sort` | 98.2 | 2.4 |
| Router, `router` | 148.4 | 94.0 |
| Router, `router_apart` | 148.4 | 96.8 |

- Two forms went out of the code after this run, and commit `27aae5c5` has them. `lists` wrote the lists of tiles of all chunks before the passes: level. `router_apart` read 32 rows at a time and summed the small parts of the products in sums of their own: slower than `router`
- In 4,992 rows of the real prompt no row has other experts than sums in f64, with the present kernel, with `router` and with `router_apart`
- The fidelity gate passes with `sort`, `router` and `lists`: 95.65% of the first choices and 96.12% of the odds, and 95.68% and 96.16% without them. The marks are 94.51% and 95.07%
- Peak footprint 19.0 GB. Swap went from 1,093 to 1,097 MB
- `router_blocks`, 64 rows by eight experts with SIMD group matrices, did not compile on Metal, whose SIMD group matrices have no sum. Once it did, it gave wrong scores on the device (mean error 8.8e-2) and right ones in the emulation. It was only a control, so it left the code without a time and its fault was not looked for

**The error of the sums, and its cause.** The unit test then ran on the M5 Pro, at `cb6930e9`, with made weights and one large channel. It allows a largest error of 2^-20 = 9.5e-7 of the sum of sizes, and `router` and `router_staged` had 9.9e-7, with a mean of 3.9e-8. The present kernel had 1.2e-7 and 6.2e-9. The same test data, computed in f64 with one source of error at a time:

| Source of error | Mean | Largest |
| --- | ---: | ---: |
| The split into halves and the pair of small parts that is left out, sums exact | 4.4e-9 | 1.05e-7 |
| The same, with FP16 values below 2^-14 taken as zero | 4.8e-9 | 1.04e-7 |
| One FP32 sum over all inputs, four inputs an addition | 3.95e-8 | 1.40e-6 |
| The same, 16 inputs an addition | 2.0e-8 | 5.7e-7 |
| A sum for each 64 inputs, and those added at the end, four inputs an addition | 1.05e-8 | 2.2e-7 |

So the halves are not the cause. The cause is one FP32 sum over all 2,048 inputs: after the product of the large channel, every addition loses the bits below that sum. The mean on the device is that of a sum that takes four inputs an addition. That is an inference from the mean, and Apple documents no such number. The emulation adds 16 inputs at once and so showed less. The kernels now start a new sum every 64 inputs, for no more products. The limit of the test did not change.

**The repaired router and its staged form**, on the Mac mini at `611f25b4`, 2026-12-25, in the measuring turn of [issue #91](https://github.com/ddonofrio/lwie/issues/91) at 4,000 tokens:

| Check | `router` | `router_staged` |
| --- | ---: | ---: |
| Unit test, mean error of the sum of sizes | 9.22e-9 | 1.03e-8 |
| Unit test, largest error | 1.84e-7 | 2.12e-7 |
| First token, ms. Without either 2,215.5 | 2,148.0 | 2,148.9 |
| First token with the other new forms of the prompt, ms | 1,908.5 | 1,902.1 |

`router` saves 3.1% of the first token there. `router_staged` splits the rows once into a buffer, reads them 64 at a time, and has the weights in threadgroup memory. It has no measurable gain, so it left the code, and commit `611f25b4` has it. All six tests of the prompt pass, 0 of 256 rows have other experts than sums in f64, and the fidelity gate passes.

- Code: [router.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/router.metal), `lwie_prompt_sort_spread` in [experts.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/experts.metal), and [the switches](../../modules/apple-m5-pro/qwen4/compute/src/prompt/forms.rs) `sort` and `router`
- In the emulation of the device, against sums in f64 over made weights with one large channel, as a part of the sum of sizes, with a new sum every 64 inputs: the present kernel has a mean error of 8.1e-9 and a largest one of 1.9e-7, `router` 9.0e-9 and 1.6e-7, `router_staged` 1.0e-8 and 1.9e-7
- On the small model in that emulation, 256 of 256 rows choose the experts of sums in f64 with every form
- **Missing.** The time of `router` alone at 32,000 tokens, and why it stays at 94 ms.

**Weights that wait in the operands**, at `d35da97d`. The router still took 98 ms at 4,000 tokens, where its products need about 21 at the peak of the matrix units. The two forms before wrote each weight again for every 16 rows, or shared 32 KB of threadgroup memory among two SIMD groups. `router_two` writes the weights once for two sets of rows. The products of the small parts have a sum of their own over all inputs, and the large ones a new sum every 64.

- It takes the router to 55 ms, and a prompt of 4,000 tokens is 49 ms faster in the median of the pairs of four visits.
- `router_staged`, now with 8 KB of threadgroup memory and gathered scores, takes 86 ms. It wins only for 65 to 257 tokens.
- Four sets of rows gain less than two (87 against 54 ms). Threadgroups of 32 experts gain nothing.
- The errors against f64 did not grow, no row of 4,992 has other experts, and the fidelity gate passes.

[The report](../../benchmarks/results/qwen4-prompt-products/README.md#router) has every length.

**Four SIMD groups that share the weights**, `router_shared`. [The times of Splash's kernels](https://github.com/ddonofrio/lwie/issues/91#issuecomment-8073813073) for a prompt of 99,885 tokens, from another session, give its router at most 0.53 s, and LWIE's stage took 1.28 at 99,000. Splash's kernel gives 16 rows to each of four SIMD groups that share the weights in threadgroup memory. The prediction was a shorter stage with the same error, because each weight is then split once for 64 rows and not for 32.

- The stage took 0.92 s at 99,000 tokens, 28% less, one visit each with the fan automatic.
- With the fan at its maximum the first token comes 7 to 11 ms earlier at 65 to 449 tokens and at 769, medians of 12 pairs in one process. At 513, 1,025 and 4,000 tokens it is level. `router_staged` is no faster at any length.
- The unit test on the M5 Pro gives the mean error of `router_two`: 9.27e-9 of the sum of sizes, and 1.93e-7 at most. On the Mac mini the logits, hidden rows and captured blocks of the gate's texts have the same bits with both forms.
- The rest of the distance to Splash's kernel is not explained. LWIE's form also splits the rows, which Splash rounds to BF16.

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.
- 2026-12-25 · First run. `sort` and `router` win at both lengths and join `Forms::BEST`. The sort did as predicted. The router took 94 ms, not 25 to 50.
- 2026-12-25 · The unit test on the device found the loss of one long sum. A sum for each 64 inputs repaired it. `router_staged` gave no gain and went out.
- 2026-12-25 · `router_two` wins at 4,000 and 32,000 tokens and joins `Forms::BEST`. The earlier finding, that the way of the operands does not matter, was wrong: it compared two ways that both cost too much.
- 2026-12-25 · `router_shared` wins at 1,025 and 4,000 tokens and joins `Forms::BEST`. `router_two` stays as its control.

- 2026-12-26 · Timed again with the fan at its maximum, from 65 to 4,000 tokens. `router_shared` wins or is level at every length, so it stays on for all of them.

## Next step

[Issue #211](https://github.com/ddonofrio/lwie/issues/211) brought the router closer to the rate of the matrix units and took `router_staged` out of the code ([QWEN4-91](qwen4-91.md)).
