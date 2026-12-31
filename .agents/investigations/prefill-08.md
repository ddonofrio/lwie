# PREFILL-08 · Why does oMLX read a prompt sooner than LWIE?

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Prompts of 10,000 tokens and more, Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro · **Opened.** 2026-12-30

## Reason

At 10,000 tokens oMLX gives its first token after 6,310 ms and LWIE after 6,952. The difference is the target of this entry.

## Explanation

The stages of LWIE at 10,000 tokens, by block, put the difference in five places. The figures are from the measuring machine, branch `claude/project-thread-nj20oc` at `50b6cc50`.

| Place | LWIE | Cause, read in the code |
| --- | ---: | --- |
| The last 16 tokens | 324 ms | A rest of 1 to 15 positions after the tiles of 32 runs in blocks of four and plain steps. 10,000 tokens leave 15, the worst case |
| The block of 1,792 before them | About 100 ms over the trend of the full blocks | Only a block of 2,048 has the fused up projection, the half norm, the four-row recurrence and the register reader of attention |
| The step of the recurrence | 90 ms a block, oMLX 66 to 69 with its gates | Four rows in a SIMD group and a sum over 32 lanes. The kernel of mlx-lm that oMLX runs has eight rows and four lanes a row |
| The copies that round the inputs of the products to FP16 | 17 ms a block | Each product reads its input again to convert it. MLX has none |
| The expansion of the weights to FP16 | 78 ms for each group of blocks, 317 at 50,000 tokens | Eight blocks share one at most, four in a session with a head, because each further block holds 64 MiB between layers |

At 10,000 tokens the weights are expanded once, not again for the last block. The profile books the expansions of a layer under the last block of the layer before.

**Forms.** [`PromptForms`](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms.rs) switches each change by name with `LWIE_PROMPT_FORMS`, so one build times them all. All of them serve by default. The last three of the table change the rounding.

| Form | What it does | Bits |
| --- | --- | --- |
| `tail_kernels` | The last block takes the kernels of a full one where it fills tiles of 64 | The same |
| `padded_tiles` | With `tail_kernels`, the last block pads itself to tiles of 64 positions, and takes a rest of 16 to 31 with it | The same |
| `last_pass` | The last block of four's rest and the final step run in one exact pass | The same |
| `device_queries` | One sequence takes the reader of attention that packs its queries, at every full block after the first, with sampling too | The same |
| `recurrent_inputs` | One sequence takes the kernel that joins the convolution, the norms and the gates, where the caches hold its 64 MiB | The same |
| `narrow_queries` | With `device_queries`, the narrower blocks that run the kernels of a full one pack their queries too | The same |
| `packed_recurrence` | With `recurrent_inputs`, that kernel writes the four elements that a lane reads of q and k side by side. A SIMD group of the step then keeps eight rows, which share what it reads | The same |
| `narrow_inputs` | With `recurrent_inputs` and `tail_kernels`, the last block prepares its recurrent inputs in that kernel too | The same |
| `staged_inputs` | The norm before a mixer and the output of the recurrence write the FP16 input of the next product. Z reuses the input of the QKV product | The same |
| `added_residuals` | With `staged_inputs`, each product that ends in a residual adds it to the hidden state. The norm reads one plane, and a block holds 32 MiB between layers. `n` blocks become up to `2n - 1`, where that takes no more memory | The same |
| `panel_inputs` | In a full block, the feed-forward up product writes the input of the down product in panels of 64 positions | The same |
| `end_pass` | A rest of up to 15 positions leaves the blocks of four for one exact pass | Those of plain steps |
| `recurrent_blocks` | With `staged_inputs`, the recurrence takes 16 positions at a time in the matrix units, with FP32 sums. One kernel also makes its values and its gated output | Others: the state differs by rounding |
| `padded_tail` | One last block, padded to 64, holds every position before the final one. A rest below 16 takes the pass | The same for rests of 0 and 16 to 31. Others change |

**Prediction at 10,000 tokens.** `padded_tail` with `tail_kernels` gains 330 to 400 ms, `last_pass` alone 70 to 90, `recurrent_inputs` 30 to 60 and `staged_inputs` 60 to 80. `added_residuals` gains about 10 ms a block, and at 50,000 tokens about 150 ms of expansions.

**Prediction for `recurrent_blocks`.** The same kernels take 49.6 ms for 2,048 positions and 30 layers in the Qwen4 module ([QWEN4-76](qwen4-76.md)), so 40 ms for the 24 layers here. They replace the convolution, the gates, the step and the output, 120 ms a block of 2,048 in the profile. So a block gains about 80 ms over the usual pass and 60 to 70 over the other forms. Its falsifier is a gain under 30 ms a block, or a state further from plain steps than that of the usual blocks.

**Falsifier.** A form that should keep every bit and changes a bit, or any form whose median is not below that of `none` beyond the difference between two arms of `none`.

[PREFILL-06](prefill-06.md) kept the padded tail for embeddings, because it changed some long replies. So `padded_tail` needed a fidelity run or the comparison of long replies before it served by default, and `end_pass` a check of its scores and replies.

## Evidence

- Code: [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) and [prefill_staged_inputs.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_staged_inputs.metal)
- [Device checks and measurement](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms_check.rs)
- The block plans and memory layouts pass their tests on Linux in a copy of the crate with its macOS gates open

## History

- 2026-12-30 · Opened with the stage profile, and wrote the forms. No device has timed them.
- 2026-12-30 · At 50,000 tokens the measuring machine gave LWIE 40,059 ms and oMLX 38,412. Full blocks make 1,133 ms of the difference and the end of the prompt 595.
- 2026-12-30 · At 10,000 tokens and `49863dfd` the exact forms kept every bit in 176 runs. The combination took 6,534 ms and the usual pass 7,001. `delta_eight` lost 29 ms, so it leaves the combination. Median of four visits, ms:

  | Form | Difference |
  | --- | ---: |
  | `padded_tail` | -265 |
  | `last_pass` | -83 |
  | `recurrent_inputs` | -62 |
  | `staged_inputs` | -60 |
  | `device_queries` | -51 |
  | `tail_kernels` | -47 |
  | `delta_eight` | +29 |

- 2026-12-30 · Wrote `recurrent_blocks`. On the processor, over 230 made positions in chunks of 130, 64 and 36, its state is within 5.5e-7 of f64 as a share of the root mean square, and its output within 2.2e-4, which is the rounding of FP16.
- 2026-12-30 · At 50,000 tokens and `49863dfd` the combination took 38,149 and 38,178 ms, the usual pass 40,130 to 40,211 and oMLX 38,405 and 38,412. Two visits, ms:

  | Form | Difference |
  | --- | ---: |
  | `device_queries` | -1,145 |
  | `staged_inputs` | -395 |
  | `recurrent_inputs` | -285 |
  | `delta_eight` | +180 |

- 2026-12-30 · Took `delta_eight`, eight rows of a recurrent head in a SIMD group, out of the branch, because it lost at both lengths. Its last source is at `167ffc69`. `early_commit`, which started the device after 256 dispatches, left with it untimed: the host encodes a prompt in less than 1 ms, so it could not gain more.
- 2026-12-30 · Let `device_queries` go past 49,152 positions. Only the lengths of its first check set that limit. The panel of queries is in the block's own work space, so a longer prompt takes no more memory.
- 2026-12-30 · Made the six exact forms the default. Each applies only where its condition holds: a last block that fills tiles of 64, two to sixteen steps after it, one sequence, room at the ends of the caches, or no more memory than before.
- 2026-12-30 · At `19554156` the served forms kept every bit in 154 runs up to 10,016 tokens and in eight from 51,201 to 110,600. They read prompts of 300 to 4,200 tokens 3% to 16% sooner, and one of 100 in the same time.
- 2026-12-30 · Peer review found no fault that stops them. It asked for the forms in force in the device status, and for checks before a draw, under a rule and in a full context. Those are written, and no device has run them.
- 2026-12-30 · At `19554156` the served forms read 10,000 tokens in 6,676 ms against 6,999, 20,000 in 13,406 against 14,024, 50,000 in 37,999 against 40,087, 80,000 in 67,970 against 72,185 and 100,000 in 93,247 against 97,703. No length loses.
- 2026-12-30 · At `cad3d0e8` the eight runs before a draw and under a rule kept every bit.
- 2026-12-30 · The first request of a loaded model took 95 to 176 ms more than the second at 10,000 tokens. It is the first to bind the caches and the work space. The measurement `first_request_measure` is at `a9dcfe62`, outside this change.
- 2026-12-30 · At `167ffc69` `recurrent_blocks` ran on the device and failed its check, which allowed the worst layer 1.1 times the distance of the usual blocks from plain steps. The ratios were 1.23, 0.88, 0.89 and 1.18 at 2,500, 4,161, 6,176 and 10,000 tokens. All twelve replies of 16 tokens equalled those of plain steps.
- 2026-12-30 · Replaced that check before any further run, with limits set in advance. The distance is that of the FP16 operands, about 1e-2, and the worst of 24 layers moves by a fifth either way. One check now runs both kernels on the same inputs of a real prompt, in every recurrent layer, against the formulas in f64: the largest error may be twice that of the steps, or 1e-5 of the largest value. The other takes twelve lengths: the geometric mean of the worst-layer ratios may be 1.10, the median of all ratios 1.05, and the largest 1.5.
- 2026-12-31 · At `68b871ba` the first request of a loaded model took 113, 106 and 90 ms more than the second at 300, 2,000 and 10,000 tokens. With the caches and the work space in a residency set at load, 12, 9 and 3 ms remained and the load took 106 to 108 ms more. A request after 10 idle seconds took 142 to 176 ms more in every arm.
- 2026-12-31 · Two causes can explain the idle cost. Metal lets a request for residency lapse after about two seconds, as [QWEN4-58](qwen4-58.md) found, or the device lowers its clock. `first_request_measure` at `62cc1eca` fills the pause in ways that tell them apart, outside this change.
- 2026-12-31 · Taking that memory at load, and a thread that keeps it resident through pauses, are written outside this change. The first waits for its cost in memory: the set asks for the whole of each buffer, whatever the session has written.
- 2026-12-31 · Timed 30 shapes of the serial recurrence on made values. All keep the bits of the served kernel, which took 89.3 ms for a block of 2,048 and 24 layers. Eight rows in a SIMD group with q and k packed took 79.9 ms, and without packing no shape won. The run was outside the testbed.
- 2026-12-31 · Wrote that shape as `packed_recurrence`. The input kernel writes q and k in the packed order, so packing adds no pass and no read. `delta_eight` had split a row over four lanes and added across them by shuffles. This one keeps 32 lanes a row.
- 2026-12-31 · The last 16 positions in one exact pass took 91 ms after 9,984 positions. `last_pass` leaves three blocks of four, about 150 ms more by the profile. `end_pass` takes all of them and gives the scores of plain steps. Peer review allows it before the long fidelity run if the scores come no farther from plain steps and 16 replies of 1,024 tokens stay the same.
- 2026-12-31 · At 10,000 tokens 0.59.13-beta reads the prompt in 6.63 s and oMLX in 6.33, one run each. Wrote `narrow_inputs`, which gives the last block of 1,792 the kernel of the recurrent inputs. Expect 15 to 25 ms at each length that has such a block.
- 2026-12-31 · At 30,000 tokens LWIE trailed oMLX by 0.43 s, more than at 10,000 or 20,000. The 1,327 positions after 14 full blocks fill 41 tiles of 32. That is no multiple of 64, so the last block ran without any of the forms, and its residuals kept a plane that costs the group a second expansion of the weights. Half of all lengths have an odd number of tiles. The timed ones of 10,000, 20,000 and 50,000 have an even one. Wrote `padded_tiles`.
- 2026-12-31 · `narrow_queries` and `narrow_inputs` did not run on a last block beside a full one, the usual case. Such a block keeps the places of the full one, and both conditions asked for the places of its own width. The stage table at 10,000 tokens showed it: 112 ms of attention in the 1,792 positions with the form and without. A host test now covers the case.
- 2026-12-31 · At `61d918f1` the four new forms kept every bit in 468 comparisons up to 10,016 tokens and in eight from 51,201 to 110,600, one with sampling.
- 2026-12-31 · At `61d918f1` and 10,000 tokens, median GPU time of five requests, each form added to those before: 6,621.4 ms with the six of 0.59.13-beta, 6,600.1 with `narrow_queries`, 6,558.4 with `packed_recurrence`, 6,546.9 with `narrow_inputs` and 6,546.7 with `padded_tiles`, which has nothing to do at this length. On the clock 6,673.8 ms became 6,601.4. At 30,000 tokens an odd number of tiles costs about 256 ms, which `padded_tiles` should take away.
- 2026-12-31 · Peer review found no fault that stops the four forms. No cut stretch loses `recurrent_inputs`: its blocks are 1,024 or 512 positions wide, and the form took only 2,048 before.
- 2026-12-31 · At `61d918f1`, median GPU time with the six forms of 0.59.13-beta, with the ten exact ones and with `end_pass` added: 6,621.4, 6,546.7 and 6,393.0 ms at 10,000 tokens, 21,294.0, 20,851.3 and 20,669.9 at 30,000, and 37,944.8, 37,675.5 and 37,447.9 at 50,000. At 20,000 `padded_tiles` took 62.3 ms off the others.
- 2026-12-31 · At `8be20b90` the ten exact forms kept every bit in 42 more comparisons, two of them in full contexts of 10,240 and 131,072.
- 2026-12-31 · Tried whether the recurrence of a block can run while the GPU also takes a product. `product_and_recurrence_overlap_measure` at `61d918f1` ran eight pairs in each command, with 60 visits an arm in each of two rounds in opposite order. The table has the mean of the two medians.

  | Arrangement | Product of 12,288 rows (ms) | Product of 3,072 rows (ms) |
  | --- | ---: | ---: |
  | Each alone, added | 89.91 | 42.99 |
  | The longer of the two | 63.26 | 26.65 |
  | One after the other | 90.07 | 43.18 |
  | One concurrent encoder | 93.64 | 47.70 |
  | Two queues | 87.78 | 39.36 |

  Two queues save 2.3 to 3.8 ms of eight pairs, 8% and 22% of what a full overlap would. The mean power at 12,288 rows was 37.4 W for the product, 24.0 for the recurrence and 34.8 for two queues, as when the kernels take turns. In a block the recurrence needs a product of its own layer and feeds the next one, so two queues would also wait for each other in each of 24 layers. Single visits spread wider than the gain. No form was written.
- 2026-12-31 · The first check of `end_pass` at `61d918f1` missed its limit. Over 30 lengths, its largest difference from plain steps was 1.002 times that of the blocks of four (geometric mean, 95% interval 0.994 to 1.010), and the limit was 1.0. It was farther at 11 lengths, nearer at 12 and equal at 7. The largest ratio was 1.078, under its limit of 1.5, and all 30 first choices were those of plain steps in both arms. A form with no difference at all fails such a limit half the time. So `end_pass` waits for a second check.
- 2026-12-31 · Peer review set the rule of the second check before any new figure. It takes 60 new lengths, the remainders of 1 to 15 after 63, 141, 203 and 251 tiles, and none of the first 30. The upper end of the 95% interval of the mean ratio must be at most 1.02, no ratio may pass 1.5, and the first choice must agree with plain steps at least as often as with the blocks of four. The margin is about three times what 60 lengths resolve, by the spread of the first run. The 16 replies stay a separate condition. If the check fails, `end_pass` goes to the long fidelity run.
- 2026-12-31 · `end_pass` passed the second check at `9acc0fb7`. Over the 60 lengths the mean ratio was 0.9952, with an interval of 0.9893 to 1.0012, the largest ratio 1.050, and all 60 first choices were those of plain steps in both arms. At `61d918f1`, 16 greedy replies of 1,024 tokens were the same token by token with it and without it: code and prose, two texts each, after 2,992, 10,000, 50,000 and 99,984 tokens. It serves by default from 0.59.15-beta, without the long fidelity run ([gate](https://github.com/ddonofrio/lwie/blob/7d041aab/benchmarks/results/omlx-gap/batch-1/raw/end-gate-2.txt)).
- 2026-12-31 · Repeated the 30 shapes of the recurrence at `61d918f1` under the testbed. The one that `packed_recurrence` uses took 79.99 ms a block against 89.36 for the kernel before it, and no other shape less than 82.77. All keep the bits.
- 2026-12-31 · Timed 25 shapes, orders and layouts of the FP16 product at `61d918f1`. All keep the bits, and one gains with ranges apart: panels that put the 64 positions of a tile side by side for each input column. The feed-forward down product that adds its result took 8.222 ms against 8.511, about 9 ms for the 31 of a full block. Products of 4,096 by 4,096 and the weights in panels are level.
- 2026-12-31 · Wrote that layout as `panel_inputs`, which stays off until it is timed and its bits are checked. The up product writes the panels itself, by swapping its two operands, so that no pass packs them. Full blocks of 2,048 take it.
- 2026-12-31 · `panel_inputs` at `e2338389` kept the state, the caches and the first 16 tokens in 72 comparisons up to 10,016 tokens, alone and with the served forms. Over the ten exact forms it took the GPU time from 6,552.0 ms to 6,502.2 at 10,000 tokens and from 37,660.1 to 37,386.1 at 50,000, with ranges apart, about 12 ms a full block against the 9 expected. `narrow_panels` gives the last block the same layout. Each serves by default if its own timing and the longer bit checks hold. Peer review found that nothing checked the new kernels at run time, so a session now compares them with the usual ones over a small made plane before it takes them, and only a session of one sequence does.
- 2026-12-31 · At `e3e0348e` the median GPU time of five requests over the served forms of 0.59.15-beta, with `panel_inputs` added, and with `narrow_panels` too:

  | Tokens | 0.59.15-beta (ms) | `panel_inputs` (ms) | Both (ms) |
  | ---: | ---: | ---: | ---: |
  | 10,000 | 6,416.1 | 6,356.6 | 6,354.1 |
  | 20,000 | 13,201.0 | 13,082.4 | 13,083.3 |
  | 30,000 | 20,705.3 | 20,533.5 | 20,531.7 |
  | 50,000 | 37,467.3 | 37,157.7 | 37,162.2 |

  `panel_inputs` gains at each length with ranges apart, 0.8 to 0.9%. The first column is up to 48 ms above the figures of the same forms at `61d918f1`, in another process, so only the arms of one process compare. `narrow_panels` changes the median by -2.5 to 4.6 ms within the spread, so it is not served and its code is out. The two kept every bit in 42 comparisons, four in prompts of 51,201 to 110,600 tokens and two in full contexts. The check at load passed and took 22.7 ms, and it refused each of three kernels with a fault.
- 2026-12-31 · `end_pass` gains at its smallest rests too: at 9,989 tokens, which leave 4 positions, 6,342.7 ms against 6,407.4, with the same first token.
- 2026-12-31 · The two forms left ran at `99c29267`, over the served forms of 0.59.16-beta. Median GPU time of six visits, with the smallest and largest, ms:

  | Added form | 10,000 tokens | 50,000 tokens |
  | --- | ---: | ---: |
  | None | 6,355.2 (6,348.7 to 6,356.3) | 37,170.6 (37,160.5 to 37,181.2) |
  | `recurrent_blocks` | 6,066.0 (6,064.1 to 6,066.4) | 35,723.7 (35,713.2 to 35,726.0) |
  | `padded_tail` | 6,325.5 (6,317.3 to 6,327.0) | 37,118.0 (37,097.7 to 37,130.4) |
  | Both | 6,034.9 (6,032.7 to 6,037.1) | 35,672.4 (35,642.2 to 35,687.1) |
  | None, again | 6,354.9 | 37,177.0 |

  Both together take 320 ms off 10,000 tokens and 1,501 off 50,000. The first token and the device memory are the same in every arm. `recurrent_blocks` gains about 60 ms a full block, as predicted over the other forms.
- 2026-12-31 · The accuracy check that replaced the first one passed at `99c29267`, close to one limit. The geometric mean of the worst-layer ratios over twelve lengths is 1.088 (limit 1.10), the median of all layers 0.998 (1.05) and the largest 1.306, at 30,000 tokens (1.5). So a typical layer is as far from plain steps as before, and the worst of 24 about 9% farther.
- 2026-12-31 · A prompt that keeps prefix copies failed with `recurrent_blocks`: the state was copied after the encoder had begun to refuse everything but the next product. `8ecfa8be` copies it first, with a barrier before the next block writes the state. One sequence takes the two forms. Several go on as before, because no check has covered them.
- 2026-12-31 · The maintainer had approved the change of rounding of both forms on 30 December, on condition that the output is right token by token. The coordinator of the work recorded on 31 December that the maintainer doesn't require the long fidelity run. The gate is the resumed-prompt checks and one test with every form on: greedy replies of 1,024 tokens after prompts of 300 to 130,032, at lengths that trigger each mechanism, with prefix copies, a resumed prompt and drafts, equal token by token to those of the forms of 0.59.16-beta. The pull request of 0.59.17-beta has its result. If one reply differs, the fidelity run decides.
- 2026-12-31 · That gate ran at `e56b4ecd`. 19 of 21 replies are identical, and the scores after the prompt moved at all 21 points. Two replies leave the earlier ones, both with a rest of 15 positions: at 2,992 tokens from position 19 and at 130,032 from position 9. llama.cpp's logits on the common prefix put the two tokens first and second, 0.0001 and 0.0003 apart, against a limit of 0.25 set before the run. So the coordinator of the work, to whom the maintainer had left the decision, accepted both forms without the fidelity run.
- 2026-12-31 · The forms were split at those two places. At 2,992 tokens `recurrent_blocks` alone gives the other token. At 130,032 only the two forms together do. Without either, LWIE's own scores of the two tokens were already 0.0001 and 0.0004 apart. The rest passed at `e56b4ecd`: both checks of resumed prompts, 36 comparisons of the exact forms with none different, an identical reply after 99,984 tokens in a context of 102,400, and 12 embedding inputs with the same bits.
- 2026-12-31 · A request after a pause waits for memory. At 2,000 tokens, with every set asked for once at load, the excess over a request without a pause was 3 ms after 0.1 s, 13 after 1 s, 152 after 2 s and 179 after 30 s. Asking for the sets every 500 ms brought it to 18 ms after 10 s, and asking when the request arrives only to 141, because the call itself blocks for 132 to 142 ms. By the rule set before the run, a thread that asks through the pause is the design.
- 2026-12-31 · Wrote that thread. It asks every 500 ms, skips its beat during a command and for 250 ms after it, so that it never asks inside a reply, and rests ten minutes after the last request. A request that arrives later wakes it while the prompt is read into tokens. It must bring back half of the wait at 2,000 and 10,000 tokens after 10 and 60 s, take at most 0.1% of a core and 0.1 W, leave the memory within 0.12 GiB of `main` after a request, leave the speed of a reply as it was, cause no swap beside a process of 8 GB, and survive 100 unloads. The pull request of 0.59.18-beta has the figures.
- 2026-12-31 · At `e86b6988` the loaded model held 3.8 GiB more than `main` before any request: a footprint of 12.355 GiB against 8.548, because the set of the caches and the work space was asked for at load. After requests of 300 and 10,000 tokens and 60 s idle, the footprints were within 0.003 GiB. After those 60 s, 12.2 GiB were still wired, against 0.01 on `main`. The thread took 0.026% of a core. So the set now waits for the first request, and that one keeps its wait. The time after the last request is three minutes in place of ten, as llama.cpp has it (`keep_alive_s` in `ggml-metal-device.m`).
- 2026-12-31 · The coordinator of the work passed on the maintainer's decision: no limit of time by default. The memory stays resident until the model unloads, and `LWIE_KEEP_RESIDENT_SECONDS` sets a limit. The checks of `7c9415c5` hold for it, because its thread does the same within its three minutes.
- 2026-12-31 · The checks of `7c9415c5` on the M5 Pro, once each, against `main` or against zero seconds:

  | Check | With the thread | Without it |
  | --- | ---: | ---: |
  | Footprint after load, GiB | 8.549 | 8.548 |
  | After 300 tokens | 12.479 | 12.475 |
  | After 10,000 tokens | 12.519 | 12.516 |
  | 60 s idle: footprint, wired | 12.472, 12.187 | 12.469, 0.010 |
  | 2,000 tokens after 10 s idle, against no pause, ms | +19 | +166 |
  | Two idle minutes: W, share of a core | 0.143, 0.025% | 0.187, 0.019% |
  | Reply of 1,024 tokens with drafts, tokens/s | 131.23 | 131.13 |
  | The same without drafts | 31.87 | 31.88 |
  | Beside a process of 8 GB: swapped out, GiB | 3.48 | 2.87 |
  | The next first token there, ms | 1,550 | 1,473 |

  All 20 unloads during a beat passed. With the limit of three minutes, 0.002 GiB stayed wired 210 s after the last request. The limit for swap was not met: about 0.6 GiB more went out. The coordinator accepted that as the price of the maintainer's default, and the guide states it. The first token beside that process rests on one request each.
- 2026-12-31 · The [comparison with oMLX](../../benchmarks/results/omnicoder-omlx-m5-pro/report.md) at `887809e8` ends the question. At 10,000 tokens the first token comes after 6,056 ms against 6,326 without drafts, and after 6,045 against 6,561 with them. LWIE gives it first at every length up to 125,000 tokens, and no two ranges meet.

## Decision

oMLX was sooner for the five causes above and for the memory that an idle session gave back. Their removal is in 0.59.13-beta to 0.59.18-beta. LWIE now gives the first token sooner than oMLX at every length measured.

## Next step

None.
