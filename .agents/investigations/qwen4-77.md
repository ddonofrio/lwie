# QWEN4-77 · What do the router and the sort of the routes cost a Qwen4 prompt?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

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

- Code: [router.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/router.metal), `lwie_prompt_sort_spread` in [experts.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/experts.metal), and [the switches](../../modules/apple-m5-pro/qwen4/compute/src/prompt/forms.rs) `sort`, `router`, `router_apart`, `router_blocks` and `lists`
- In the emulation of the device, against sums in f64 over made weights with one large channel, as a part of the sum of sizes. The present kernel has a mean error of 8e-9, `router_blocks` 3.3e-8, `router` 2.1e-8 and `router_apart` 1.3e-8. All are under the rounding of one FP32 sum, 6e-8
- On the small model in that emulation, 256 of 256 rows choose the experts of sums in f64 with every form
- **Missing.** Every time and every check on the Mac mini.

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.

## Next step

Time the forms on the Mac mini at 4,000 and 32,000 tokens, count the rows with other experts on the real prompt, and run the fidelity gate with the winner.
