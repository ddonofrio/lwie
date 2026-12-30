# PREFILL-08 · Why does oMLX read a prompt sooner than LWIE?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompts of 10,000 tokens and more, Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro · **Opened.** 2026-12-30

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

**Forms.** [`PromptForms`](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms.rs) switches each change by name with `LWIE_PROMPT_FORMS`, so one build times them all. Without the variable nothing changes.

| Form | What it does | Bits |
| --- | --- | --- |
| `tail_kernels` | The last block takes the kernels of a full one where it fills tiles of 64 | The same |
| `last_pass` | The last block of four's rest and the final step run in one exact pass | The same |
| `device_queries` | One sequence takes the reader of attention that packs its queries, up to 49,152 positions | The same |
| `recurrent_inputs` | One sequence takes the kernel that joins the convolution, the norms and the gates, where the caches hold its 64 MiB | The same |
| `early_commit` | The device starts after 256 dispatches | The same |
| `delta_eight` | Eight rows of a recurrent head in a SIMD group, with the sums in the order of `simd_sum` | The same, if `simd_sum` adds as a butterfly |
| `staged_inputs` | The norm before a mixer and the output of the recurrence write the FP16 input of the next product. Z reuses the input of the QKV product | The same |
| `added_residuals` | With `staged_inputs`, each product that ends in a residual adds it to the hidden state. The norm reads one plane, and a block holds 32 MiB between layers. `n` blocks become `2n - 1` in the same memory | The same |
| `end_pass` | A rest of up to 15 positions leaves the blocks of four for one exact pass | Those of plain steps |
| `padded_tail` | One last block, padded to 64, holds every position before the final one. A rest below 16 takes the pass | The same for rests of 0 and 16 to 31. Others change |

**Prediction at 10,000 tokens.** `padded_tail` with `tail_kernels` gains 330 to 400 ms, `last_pass` alone 70 to 90, `delta_eight` up to 100, `recurrent_inputs` 30 to 60 and `staged_inputs` 60 to 80. `added_residuals` gains about 10 ms a block, and at 50,000 tokens about 150 ms of expansions. `early_commit` gains under 5, because the host encodes in less than 1 ms.

**Falsifier.** A form of the first eight that changes a bit, or any form whose median is not below that of `none` beyond the difference between two arms of `none`.

[PREFILL-06](prefill-06.md) kept the padded tail for embeddings, because it changed some long replies. So `end_pass` and `padded_tail` need a fidelity run before they serve by default.

## Evidence

- Code: [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs), [prefill_delta_eight.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_delta_eight.metal) and [prefill_staged_inputs.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_staged_inputs.metal)
- [Device checks and measurement](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms_check.rs)
- On the processor, with 32 threads as lanes and `simd_sum` as a butterfly, `delta_eight` leaves the state and outputs of the four-row kernel over 70 positions and 16 rows of two heads
- The block plans and memory layouts pass their tests on Linux in a copy of the crate with its macOS gates open

## History

- 2026-12-30 · Opened with the stage profile, and wrote the ten forms. No device has timed them.
- 2026-12-30 · At 50,000 tokens the measuring machine gave LWIE 40,059 ms and oMLX 38,412. Full blocks make 1,133 ms of the difference and the end of the prompt 595.

## Next step

Run the device checks, then time each form at 10,000, 20,000 and 50,000 tokens.
