# Qwen3.5 compute library

See [development](DEVELOPMENT.md) for the local test matrix. This private Rust package owns the device computation.

- [GGUF](src/gguf.rs) bounds metadata and tensor offsets. [The binder](src/qwen35.rs) checks every tensor against the text architecture.
- [Model bindings](src/model_bindings.rs) turn a validated directory into upload ranges and a reusable workspace. [The session](src/native_model.rs) holds the device, command queue, weights, caches and recurrent state.
- [Prefill](src/native_hybrid.rs) processes blocks of prompt tokens. [Decode](src/forward.rs) advances the sequence. [The Metal bridge](src/native_encoder.m) encodes the module's kernels on the device.
- [Prefix plans](src/prefix.rs) choose which copies of the recurrent state a prompt takes and resumes from. [The session's half](src/native_prefix.rs) takes and restores them.
- `NativeModel::hidden` runs the same prompt path and returns the final normalized hidden state in place of a token.
- [`NativeModel::scores`](src/native_sampling.rs) returns the exact raw score of every token after a prompt or a plain step. It runs the step that a declared output takes when its candidates are too few, and the steps after it go on as without it. Its [check](DEVELOPMENT.md#check-the-token-scores) has not run on the device yet.
- [Sampling](src/sample.rs) and [chat encoding](src/chat.rs) implement operations used with a resolved profile. The [fixtures](tests/fixtures/qwen35.rs) let contributors exercise the contract with synthetic directories.

The feature set in the [manifest](Cargo.toml) compiles tiled and split feed-forward weights, FP16 K/V storage, matrix attention, prepared recurrent gates, FP16 prompt operations and exact vocabulary selection. Runtime selection depends on the request shape.

The native model owns its wide prompt block selection and chunked reader. Its setters retain the same automatic width and reader selection for the default configuration. The [module controls](../plugin/README.md#model-local-tuning) provide explicit choices to each instance.

Neighbouring blocks of an FP16 prompt share one FP16 expansion of each weight tensor. [The encoder](src/prefill_shared.rs) records the blocks and interleaves them, so outputs and state stay bit-equal. Up to four blocks share it, or eight in prompts of 10,000 to 50,000 tokens and of 90,000 or more. The first of these ranges needs a session of one sequence, a prompt that runs whole and room for the memory, and goes back to four otherwise. With the prediction head and three prefix copies loaded, prompts of 7,169 to 32,000 tokens share between three and those from 90,000 on between six, which keeps the memory limit. These counts set the memory. Blocks whose products add their own residuals keep one plane between layers in place of two, so up to `2n - 1` blocks share where `n` are selected, as long as they take no more memory than `n` did. `set_shared_prompt_blocks` fixes `n`, and one turns sharing off. A [measurement](DEVELOPMENT.md#measure-shared-weight-expansions) compares both.

A session takes fourteen [forms of the prompt pass](src/prompt_forms.rs), each where it applies. Eleven of them leave the same bits. One sequence packs its queries before every attention block after the first, and prepares its recurrent inputs in one kernel where the ends of the caches have room. That kernel writes the four elements of q and k that a lane reads side by side, an order that only its own step reads. A last block pads itself to tiles of 64 positions and runs the kernels of a full one. In a full block, the feed-forward up product writes the input of the down product in panels of 64 positions, the order in which its tiles read it. The two to sixteen steps after the last block run in one exact pass. The other three change the rounding. `recurrent_blocks` runs the recurrence of one sequence 16 positions at a time in the matrix units, with FP32 sums. It needs macOS 27, and without it the recurrence goes one position at a time. `padded_tail` gives the last block every position before the final one, unless a full block leaves fewer than 16. `end_pass` leaves up to 15 such positions to the last pass, which reads them with the arithmetic of plain steps. `NativeModel::prompt_forms()` names the ones in force. `LWIE_PROMPT_FORMS` chooses them by name, and `none` takes none. The [checks](DEVELOPMENT.md#check-the-prompt-forms) compare the bits and the time ([PREFILL-08](../../../../.agents/investigations/prefill-08.md)).

`NativeModel::keep_ready`, or `MtpHead::keep_ready` with a head, puts the caches, the work space and the head in a residency set beside that of the weights. They take no memory for it before the first request. Metal lets a set lapse after one to two idle seconds, and the next command then waits for all of it. So [a thread](src/residency.rs) asks for the sets every 500 ms while no reply runs, from the first request until the model unloads. `NativeModel::arrive` tells it of a request before its first command. `LWIE_KEEP_RESIDENT_SECONDS`, read there, sets a limit after the last request, and zero stops the thread. The [checks](DEVELOPMENT.md#check-the-memory-between-requests) time a request after a pause.

The [adaptive prediction loop](src/mtp_session.rs) serves generation in the [native module](../plugin/README.md#multi-token-prediction). `stream_mtp` hands each verified token to a callback in order and stops when the callback returns false. `generate_mtp` collects the same tokens for the checks. The optional [four-draft measurement loop](src/fixed_mtp.rs) uses the existing verification and rollback primitives. The [prediction protocol](../../../../benchmarks/omnicoder-mtp.md#measure-four-token-proposals) specifies how it receives weights and accounts for proposals.

## Paired generation defaults

The standard build enables two optimizations for a native session with exactly two sequences. Load one set of weights with `NativeModel::load_sequences`. Call `enable_speculation()` to allocate the shared workspace and `set_sampling(Some(Params::recommended(seed)))` to select the recommended sampler. Both setup orders prepare the sampler automatically. Complete setup before preparing the prompts. The workspace also serves ordinary paired steps.

- The [first projection cache](src/first_projection.rs) holds 256 exact layer-zero rows in idle blocked-prefill storage. An ordinary step with one token per lane restores both rows together on a hit. Otherwise it computes the projections and saves rows. The next blocked prefill clears the metadata before reusing the storage.
- The [five-bit vocabulary screen](src/paired_sampling.rs) uses a fifth bit and a residual bound to identify candidates. It scores the finalists with the original Q8_0 weights. It applies to ordinary paired sampling on M5 Pro with the complete recommended policy, including temperature 0.6, top-k 20 and top-p 0.95. Preparation checks the 128,133,120-byte allocation against device limits. Full scoring serves the pair when workspace is tight.

Inspect `pair_options()` at load time. Use `set_pair_options(PairOptions { first_projection_cache, five_bit_vocabulary })` before workspace setup for per-session controls. For process-wide defaults set `LWIE_FIRST_PROJECTION_CACHE` and `LWIE_PAIRED_SAMPLING` independently to `0` (off) or `1` (on). Each unset switch defaults to on for eligible pairs.

Read `pair_optimization_counts()` before and after each request. The differences count successful restore, save and five-bit passes in that order. A requested option describes eligibility. These counters establish actual execution. Greedy pairs can use the projection cache. Single-sequence requests and draft verification use their dedicated paths. The current public SDK serves one sequence per resident instance.

## Matrix products of joint passes

`NativeModel::set_matrix_products(true)` runs the projections of a joint pass of five columns or more [in the matrix units of the M5](src/spec_matrix.metal). `enable_speculation()` turns it on in sessions of two sequences or more on the M5 Pro. `LWIE_SPEC_MATRIX=0` keeps the exact kernels, and `set_matrix_products(false)` returns to them. `matrix_products()` says which ones serve. The positions are rounded to FP16 once for each group of products, and the work that each sequence does on its own state overlaps in a concurrent encoder. A step of eight requests of 10K takes 48.3 ms in place of 61.6 ([SPEC-05](../../../../.agents/investigations/spec-05.md), after [SPEC-03](../../../../.agents/investigations/spec-03.md)).

A session of two sequences runs passes of up to sixteen columns there, and one of three or more up to thirty-two, so its requests carry drafts ([SPEC-05](../../../../.agents/investigations/spec-05.md)). `LWIE_SPEC_COLUMNS` sets 8, 16 or 32. The prediction head catches all of them up and drafts for all in one read of its weights. Two, four and eight requests of 10K generate at 229.5, 354.0 and 353.3 tokens/s with MTP. Two live requests whose drafts are often wrong keep the exact passes.

The units round, so a greedy reply can depend on the requests beside it. In 4,096 positions the first choice was that of plain steps in all but three. Passes of one sequence, plain steps and every narrower pass keep the exact kernels.

The checks need the model and the Mac alone. Take the times [on the steady testbed](../../../../benchmarks/steady.md):

```sh
export LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf
cargo test --release --lib -- --ignored --nocapture matrix_products_stay_near
cargo test --release --lib -- --ignored --nocapture matrix_products_measured_in_place
LWIE_MATRIX_CONTEXT=10000 cargo test --release --lib -- --ignored --nocapture matrix_products_measured_in_whole_steps
LWIE_MATRIX_CONTEXT=10000 LWIE_MATRIX_LANES=5 cargo test --release --lib -- --ignored --nocapture matrix_products_measured_in_whole_steps
cargo test --release --lib -- --ignored --nocapture matrix_inputs_stay
cargo test --release --lib -- --ignored --nocapture a_position_past
cargo test --release --lib -- --ignored --nocapture matrix_products_keep_the_first_choices
```

`LWIE_MATRIX_SWEEP` names the shapes to check and time, as `positions:hold:parts:lanes`, for example `8:bf16:8:1,8:stored:8:1`. The holds are `bf16`, `fp16`, `stored` and `simd` (SIMD-group matrices of 8 by 8, as llama.cpp multiplies). `LWIE_MATRIX_HOLDS` names the forms whose first choices are counted beside the engine's.
