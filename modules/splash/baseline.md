# Where LWIE spends a request

> **Speeds on this page are provisional.** [Why](../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the Splash study](README.md)

These figures bound every candidate. They combine tensor shapes from the [binder](../apple-m5-pro/qwen3.5/compute/src/qwen35.rs) with timings from the [v0.0.1 study](../../benchmarks/results/omnicoder-m5-pro-v2/README.md). The device was an M5 Pro with a 16-core GPU and 24 GiB. Apple states up to 307 GB/s of memory bandwidth for M5 Pro ([announcement](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/)).

**All derived values are estimates,** except in [the results](#results-on-the-m5-pro), which the engine's [profile modes](../apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs) measured.

## Bytes one token reads

Q8_0 stores 34 bytes per 32 weights.

| Group | Tensors per layer | Weights per layer | Layers | Weights |
| --- | --- | ---: | ---: | ---: |
| Feed-forward | gate and up 12,288 × 4,096, down 4,096 × 12,288 | 150,994,944 | 32 | 4,831,838,208 |
| Recurrent mixer | qkv 8,192 × 4,096, gate and out 4,096 × 4,096, alpha and beta 32 × 4,096 | 67,371,008 | 24 | 1,616,904,192 |
| Attention mixer | q 8,192 × 4,096, k and v 1,024 × 4,096, out 4,096 × 4,096 | 58,720,256 | 8 | 469,762,048 |
| **Trunk** | | | | **6,918,504,448** |
| Output head | 248,320 × 4,096 | | | 1,017,118,720 |

The trunk is 7.35 GB packed. The output head is 1.08 GB. Exact vocabulary selection reads its 18-byte high planes first, 0.57 GB, and then the possible winners. A plain decode step therefore reads about 7.9 GB of weights.

Each attention layer stores a key and a value of 1,024 FP16 elements per position. Eight layers hold 32,768 bytes per position, 3.3 GB at 100K.

## Generation

| Measurement, first use | Value | Derived |
| --- | ---: | --- |
| Plain generation at 10K | 32.732 s for 1,023 intervals | 32.0 ms per token, 31.25 tokens/s |
| Plain generation at 100K | 45.007 s | 44.0 ms per token |
| Plain generation at 110K | 22.04 tokens/s | 45.4 ms per token |
| MTP generation at 10K | 11.542 s | 11.3 ms per token, 88.6 tokens/s |
| MTP generation at 110K | 69.98 tokens/s | 14.3 ms per token |

**Weights.** At 10K the cache holds 0.33 GB, about 1.2 ms of reading. The remaining 30.8 ms read 7.9 GB, about 257 GB/s. That is 84% of the stated device bandwidth. A perfect weight reader gains at most 19%, and the GPU shares the bus with nothing else at that point.

**Cache.** From 10K to 110K each token costs 13.4 ms more and reads 3.3 GB more. The cache reader moves about 245 GB/s.

**Consequence.** Plain decode is a memory-bandwidth problem. A technique speeds it up only if a token reads fewer bytes, or if one pass over the bytes serves several tokens. The [pass costs](../apple-m5-pro/qwen3.5/compute/src/speculate.rs) agree: a pass that verifies four positions costs 1.13 plain steps, five cost 1.18 and eight 1.60. The measured MTP ratio of 2.8× at 10K follows from that.

## Prompt processing

| Measurement, first use | Value | Derived |
| --- | ---: | --- |
| First token at 10K | 7.451 s | 1,342 prompt tokens/s |
| First token at 100K | 111.222 s | 899 prompt tokens/s |

One prompt position needs 6.92 × 10⁹ multiply-adds in the trunk, 13.8 GFLOP. At 1,342 tokens/s the device delivers 18.6 TFLOP/s of matrix products, including the CPU share of the [hybrid split](../apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs).

Prompt work is bounded by arithmetic and by operand traffic inside the product, since every weight serves 1,024 or 2,048 positions. The [prefill note](prefill.md) sizes the staging traffic against that.

## The first three measurements

These measurements decide [SPLASH-07](weight-layout.md) and [SPLASH-03](kv-cache.md), and record what weight staging still costs prompts after [SPLASH-02](../../.agents/investigations/splash-02.md). They belong to issue [#29](https://github.com/ddonofrio/lwie/issues/29). The [results](#results-on-the-m5-pro) follow the protocol. The FP16 and int8 product rates are already in the SPLASH-02 record.

### Instruments

| Figure | Instrument | Why |
| --- | --- | --- |
| Read rate per projection family | [`measure_multi_position_projections_in_place`](../apple-m5-pro/qwen3.5/compute/src/spec_q8_check.rs), pass `Base` | Runs every tensor of a family with the plain step's kernel in one command buffer. It separates the recurrent and attention projections, which share a kernel and shapes. |
| Shares of a plain step | `LWIE_STEP_PROFILE=alternate` | Whole and split steps take turns. Their difference prices the command boundaries, which [stage_profile.py](../../scripts/stage_profile.py) subtracts. |
| Shares of a prompt | `LWIE_PREFILL_PROFILE=stages`, with `coarse` as the unsplit control | Prompt stages last milliseconds, so the boundaries weigh little. Neighbouring blocks share one weight expansion, which the log counts once, under the block that was current when it ran. The tool adds the blocks together, so read the shares of the whole prompt. |

The step profile adds all layers of a shape together. A 4,096 × 4,096 product lasts about 70 µs by estimate, so the cost of a command boundary can move its rate by more than the 5% that the decision needs. The family rates therefore decide SPLASH-07 and the step profile checks them. The plain step is measured with `mtp_head=off`. The profile covers plain steps only, so its shares describe that path and the served default, which drafts, needs its own measurement.

### Decision rules, fixed before the run

A technique can gain at some lengths and lose at others. Each rule therefore closes only the range it measured, and a technique that gains in part of the range is enabled for that part. Before any question closes, its journal entry also names the other ways to reach the same gain and why each one fails.

- **SPLASH-07.** Weight reads do not depend on the context, so the range here is the pass width: the plain step and passes of 2, 4, 8 and 16 positions. At each width compare the recurrent and attention families with the faster of the two feed-forward layouts. A family below 95% of it opens the experiment for that family and those widths, with `recoverable_share` as the bound. The question closes only if both families reach 95% at every width. Both processes must agree. This replaces the 230 GB/s threshold of issue #29, which could leave a recoverable gap unexplored.
- **SPLASH-03.** Record the time and share of the `attention` stage, the only one that reads the cache, at 10K, 50K and 100K. A share under 10% at 100K closes the question up to 100K for plain steps only. Longer contexts stay open, because the share grows with the length. The served path drafts, and its passes read the cache once or more per pass, so it needs its own figure before it closes: the v0.0.1 report already shows 3.0 ms of 14.3 ms per token added between 10K and 110K. With a share of 10% or more at some length, the next step is the synthetic int8 score kernel, and the three times give the length from which it can pay.
- **SPLASH-02.** Shared expansions are the default, so this records the staging that remains and reopens or closes nothing by itself. Up to four blocks share an expansion, and eight from 90,000 tokens. With the prediction head and three prefix copies loaded, prompts of 7,169 to 32,000 tokens share between three and those from 90,000 on between six. These runs load neither, so they use four, which expands each tensor as often at 300, 1K and 10K. A prompt of 300 tokens has one block and shares nothing. Record the share at 300, 1K and 10K. Where it is 2% or more, name the length in the journal as the range for a further variant.

### Commands

Use an idle M5 Pro with the service and other inference stopped. Set `MODEL` to OmniCoder-9B Q8_0, and `IDS_10K` and `IDS_100K` to the ID arrays of the 10K and 100K code prompts, all as absolute paths. Run from the repository root, one command at a time.

```sh
unset CARGO_TARGET_DIR LWIE_MODULE_PATH LWIE_PROFILE_DIR LWIE_STEP_PROFILE LWIE_PREFILL_PROFILE
OUT="$HOME/lwie-stage-profile-$(git rev-parse --short HEAD)"
MODULE="$PWD/target/release/liblwie_module_qwen35.dylib"
COMPUTE=modules/apple-m5-pro/qwen3.5/compute/Cargo.toml
mkdir -p "$OUT"
take() { python3 -c 'import json, sys; json.dump(json.load(open(sys.argv[1]))[:int(sys.argv[2])], open(sys.argv[3], "w"))' "$@"; }
take "$IDS_100K" 50000 "$OUT/ids-50k.json"
take "$IDS_10K" 1000 "$OUT/ids-1k.json"
take "$IDS_10K" 300 "$OUT/ids-300.json"
{ git rev-parse HEAD; git status --short; sw_vers; pmset -g batt; pmset -g therm; sysctl vm.swapusage; shasum -a 256 "$IDS_10K" "$IDS_100K"; } > "$OUT/host.txt"

cargo build --release --locked --workspace
cargo build --release --locked -p lwie --example benchmark
cargo test --release --locked --manifest-path "$COMPUTE" --lib --no-run
python3 scripts/stage_profile.py job "$MODEL" "$MODULE" "$IDS_10K" 257 > "$OUT/decode-10k.json"
python3 scripts/stage_profile.py job "$MODEL" "$MODULE" "$OUT/ids-50k.json" 129 > "$OUT/decode-50k.json"
python3 scripts/stage_profile.py job "$MODEL" "$MODULE" "$IDS_100K" 129 > "$OUT/decode-100k.json"
python3 scripts/stage_profile.py job "$MODEL" "$MODULE" "$OUT/ids-300.json" 1 > "$OUT/prompt-300.json"
python3 scripts/stage_profile.py job "$MODEL" "$MODULE" "$OUT/ids-1k.json" 1 > "$OUT/prompt-1k.json"
python3 scripts/stage_profile.py job "$MODEL" "$MODULE" "$IDS_10K" 1 > "$OUT/prompt-10k.json"

# 1. Family rates, two processes.
for n in 1 2; do
  LWIE_TEST_GGUF="$MODEL" cargo test --release --locked --manifest-path "$COMPUTE" --lib measure_multi_position_projections_in_place -- --ignored --test-threads=1 --nocapture > "$OUT/families-$n.log" 2>&1
  python3 scripts/stage_profile.py families "$OUT/families-$n.log"
done

# 2. Plain steps at 10K, 50K and 100K.
for size in 10k 50k 100k; do
  LWIE_STEP_PROFILE=alternate target/release/examples/benchmark < "$OUT/decode-$size.json" > "$OUT/decode-$size.out" 2> "$OUT/decode-$size.log"
  python3 scripts/stage_profile.py decode "$OUT/decode-$size.log"
done

# 3. The 300, 1K and 10K prompts: unprofiled, unsplit and split.
for size in 300 1k 10k; do
  target/release/examples/benchmark < "$OUT/prompt-$size.json" > "$OUT/prompt-$size.out"
  for mode in coarse stages; do
    LWIE_PREFILL_PROFILE=$mode target/release/examples/benchmark < "$OUT/prompt-$size.json" > "$OUT/prompt-$size-$mode.out" 2> "$OUT/prompt-$size-$mode.log"
    python3 scripts/stage_profile.py prompt "$OUT/prompt-$size-$mode.log"
  done
done
```

Each benchmark process serves its request twice, before and after reset. It sets `prefix_snapshots` to 0 where the module has that option, so the second visit processes the whole prompt again. The runs take about 11 minutes by estimate from the v0.0.1 times, of which the 50K and 100K prompts take about 6. Reserve 25 minutes with the builds.

Accept the run when these hold. Otherwise report the figure without a verdict.

- Every line of the `.out` files has `cache_hits` 0, and `observed.settings.prefix_snapshots` 0.
- `spread` of each family is at most 1%, one fifth of the 5% that separates the outcomes. The tool answers `repeat` for a noisier width. More rounds can only widen a range from minimum to maximum, so run more processes and compare their medians. This last advice was corrected after the run. It used to ask for more rounds.
- The step profile ranks the families as the family rates do, once `boundary_part` is considered.
- The output IDs in `decode-10k.out` begin with the reference IDs of the prompt.
- The wall time of each split visit is within 5% of the unprofiled `prefill_end_ns - prefill_start_ns`.

### Results on the M5 Pro

Taken on 2026-12-24 at commit `9ebc85d`, whose engine is that of 0.5.0-alpha, with OmniCoder-9B Q8_0, the prediction head off and prefix reuse off. The logs are in `.build/stage-profile-evidence` in the checkout on the Mac mini.

**Acceptance.** Two criteria failed, and the readings below respect that.

| Criterion | Result |
| --- | --- |
| Every prompt processed whole | Held in every line |
| Family spread of at most 1% | **Failed** at every width in all four runs, two processes of 9 rounds and two of 27. The tool answers `repeat`, so the rules give no verdict on SPLASH-07. |
| Step profile ranks the families alike | Held in part. Both feed-forward shapes are the fastest in both instruments and swap places. |
| Output IDs unchanged by the profile | Held for 257 of 257, in both visits |
| Split prompt within 5% of the unprofiled time | Held for the second visits (-0.5%, +0.2% and +2.7%). **Failed** for the first ones (+242%, +192% and +8%), which are left out. The cause was not investigated. |

**Families.** Read rates in GB/s, the lowest and highest median of the four runs. `Bound` is the part of the time of all projections, the full output head included, that the recurrent and attention families would save at the rate of the faster feed-forward layout. In the plain step it is 0.42 to 0.48 ms, 1.3% to 1.5% of a whole step at 10K.

| Positions per pass | Gate and up | Down | Recurrent | Attention | Bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1, plain step | 295.5 to 296.8 | 290.7 to 291.5 | 278.3 to 280.1 | 277.5 to 279.0 | 1.4% to 1.6% |
| 2 | 294.9 to 296.0 | 277.5 to 279.4 | 266.1 to 267.5 | 275.0 to 276.4 | 2.5% |
| 4 | 290.2 to 292.5 | 255.2 to 256.5 | 259.6 to 260.5 | 268.1 to 268.9 | 2.6% to 2.9% |
| 8 | 191.8 to 192.4 | 185.4 to 186.7 | 181.4 to 181.7 | 186.2 to 186.3 | 1.3% to 1.4% |
| 16 | 94.3 to 94.4 | 100.2 | 99.0 | 101.8 to 101.9 | 0.2% |

The spread criterion failed on isolated samples: the medians of the four runs differ by less than 1% in every cell. This observation was made after the run, so it guides the next experiment and closes nothing.

**Plain steps.** Medians of 256 whole and 256 split steps at 10K, and 128 of each at 50K and 100K. A command boundary costs 1.3 to 1.6 µs.

| Context | Step | Attention stage | Share | Cache read rate |
| ---: | ---: | ---: | ---: | ---: |
| 10K | 31.08 ms | 1.38 ms | 4.4% | 238 GB/s |
| 50K | 36.38 ms | 6.59 ms | 18.1% | 249 GB/s |
| 100K | 42.93 ms | 13.14 ms | 30.6% | 249 GB/s |

The rest of the step stays between 29.7 and 29.8 ms, so the cache explains the whole slowdown. The share reaches 10% near 25,000 tokens, by interpolation.

| Product, all layers | Time at 10K | Rate |
| --- | ---: | ---: |
| Gate and up, 24,576 × 4,096 | 11.87 ms | 288 GB/s |
| Down, 4,096 × 12,288 | 5.89 ms | 291 GB/s |
| 8,192 × 4,096 | 3.97 ms | 287 GB/s |
| 4,096 × 4,096 | 3.67 ms | 272 GB/s |
| Keys and values, 1,024 × 4,096 | 0.30 ms | 236 GB/s |
| Recurrent alpha and beta, 64 × 4,096 | 0.15 ms | 45 GB/s |

**Prompts.** Second visits, as parts of the summed stage times. Neighbouring stages overlap, so that sum exceeds the wall time by up to 16%.

| Prompt | Unprofiled time | Weight staging | Input staging | Products | Attention | Other |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 509 ms | 16.2% | 2.0% | 73.6% | 0.7% | 7.5% |
| 1K | 905 ms | 8.4% | 3.3% | 70.2% | 1.3% | 16.8% |
| 10K | 7,061 ms | 5.1% | 2.0% | 76.5% | 5.8% | 10.6% |

**What follows.**

- **[SPLASH-03](../../.agents/investigations/splash-03.md) opens for long contexts.** At 50K and 100K the share passes 10%. The next step is the synthetic int8 score kernel. At half the bytes and the same rate the ceiling is 9% of a plain step at 50K and 15% at 100K. **Estimate.** The path that drafts still needs its own figure.
- **[SPLASH-07](../../.agents/investigations/splash-07.md) stays open, with a small bound.** Its [entry](../../.agents/investigations/splash-07.md) explains why kernel shapes come before a new layout.
- **[SPLASH-02](../../.agents/investigations/splash-02.md) leaves staging above 2% at the three lengths,** and most in prompts of one block.
