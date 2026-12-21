# Conversation token 770 diagnostic

The unscored replay and the score probe both use the original 10,000 prompt IDs, 131,072-position capacity and 1,024-token greedy budget. The stock and LWIE probes read the two candidate rows after the engines select token 770. The next input is still determined by each engine's original greedy selection. Compare scores only after the instrumented build reproduces both original streams and both engines share the 770 preceding output IDs.

## Verify the archived replay

Run this from the repository root with the archived evidence unpacked and the child ledger restored.

```sh
export PYTHONPATH="$PWD/benchmarks"
"$BENCHPY" -B "$DIAGNOSTIC/verify_replay.py" "$WORK" --runner "$DIAGNOSTIC/conversation.py"
```

The input and output checks use files in the release. They require no model weights, executables or GPU. The offline checks link the original attempt to the short ledger, verify the replay job and raw evidence by digest, and recompute the token and byte differences. The original host paths are provenance strings. The verifier resolves the corresponding prompt and reference from the restored bundle.

## Prepare and run the score probe

Only use an idle measurement host. Set `LLAMA_SRC` to the clean llama.cpp source used for the pinned libraries. Use `$WORK` and the machine-wide `$LOCK` from the measured study. The following commands apply the instrumentation to fresh copies by matching unique source anchors. The original source archives, Metal kernels, builds, model and ledgers remain intact.

```sh
test "$(git -C "$LLAMA_SRC" rev-parse HEAD)" = 7b923e60af99239b876f33c192b736623ab573cf
scratch=$(mktemp -d /private/tmp/lwie-scores.XXXXXXXX)
"$BENCHPY" -B "$DIAGNOSTIC/test_diagnostic.py"
"$BENCHPY" -B "$DIAGNOSTIC/instrument.py" "$WORK" "$scratch/src"
sh "$scratch/src/stock/build-llama.sh" "$LLAMA_SRC" "$WORK/stock" "$scratch/stock-adapter"
(
  cd "$scratch/src/lwie"
  CARGO_TARGET_DIR="$scratch/target" cargo build --release --locked \
    --features lwie-module-qwen35/bench-mtp -p lwie-module-qwen35 --lib
)
lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i "$BENCHPY" -B \
  "$DIAGNOSTIC/score_replay.py" "$WORK" "$scratch/stock-adapter" \
  "$scratch/target/release/liblwie_module_qwen35.dylib"
```

The stock wrapper reads the same output row its unchanged sampler used. LWIE records the original kept logits and uses its existing `VocabExactSeed` entry point to read the same two rows from the same resident normalized hidden vector. The probe submits that extra dispatch after greedy selection with a scratch buffer of its own. It uses the original weight layout, lane assignment, FP32 arithmetic and SIMD reduction. A pruned original logit appears as negative infinity in the recorded bits. The probe checks that each original finite logit equals the separately read score bit for bit. Capture runs one engine at a time and stores the original output stream, two score records and pinned jobs under `WORK/replay/`. The timing from these instrumented runs is diagnostic.

If either engine changes its outputs or the readback disagrees with a finite LWIE kept logit, keep the raw attempt and leave the score comparison unqualified. The two score rows can establish the margin on this shared prefix. A layer-level cause requires additional evidence.

Verify the archived score probe after restoring the benchmark ledgers:

```sh
"$BENCHPY" -B "$DIAGNOSTIC/verify_scores.py" "$WORK" --runner "$DIAGNOSTIC/conversation.py"
```

The check matches each diagnostic stream to its original, compares the generated prefixes, decodes the recorded IEEE 754 score bits and verifies every receipt. Publish the evidence selected by `verify_replay.replay_files` and `verify_scores.score_files`. Both accept the restored work directory and the optional path to the exact original `conversation.py`. Call their companion validators after restoring the release.
