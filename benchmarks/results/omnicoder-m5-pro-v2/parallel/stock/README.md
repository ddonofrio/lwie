# Stock parallel adapter acceptance

The adapter accepts the stock benchmark job JSON on standard input and emits exactly two JSON lines, `first` and `reset`. Run the off and MTP arms in separate processes under the shared machine lock. Complete the first process before starting the second. Use the existing artifact identity record and pinned stock libraries at llama.cpp revision `7b923e60af99239b876f33c192b736623ab573cf`. An accepted pair must generate 1,024 tokens for each original lane in both arms and both visits, with the same token IDs and piece bytes.

| Input IDs per lane | Context per lane | Concurrent lanes |
| --- | --- | --- |
| 50,000 | 51,200 | 1, 2 |
| 10,000 | 12,288 | 1, 2, 4, 8 |

## Native batch evidence

Keep the existing JSON fields and lane order. Record the per-visit `observed.dispatch.parallel_batches` array alongside the existing dispatch fields. Each event is `[phase, start_ns, end_ns, [[lane_index, rows], ...]]`. Lane indices refer to the original input order and use the same zero-based index as `requests[i].request_id`. Record the actual members at the native call boundary and retain the array for both visits. Dispatch settings such as the sequence count remain stable between visits.

- `reset` covers the native state reset and reset of the speculative context when enabled. It starts at the reset visit's batch start and reports an empty lane list.
- `prompt` covers one batched target prompt processing call and its corresponding speculative update in MTP mode. Row counts come from the supplied llama.cpp batch. Synchronize before recording completed work.
- `decode` covers one batched target decode in the off arm. Each participating lane contributes one anchor row.
- `draft` covers a single stock speculative call over the participating lanes. Its counts are the effective proposals returned to the adapter. Use the event duration for `draft_ns` in every participating lane's step record.
- `verify` covers a single batched target verification, stock speculative update, and acceptance and rollback. A participating lane contributes its anchor and its returned proposals. Record the event end before publishing the buffered outputs. Use the event duration for each participating lane's `verify_ns`. These per-lane timings overlap and should be counted once per native batch when deriving batch costs.

Each active lane requests `min(4, remaining output budget)` proposals, excluding the token already delivered after prefill or the preceding step. The pinned stock single-head MTP implementation caps its internal draft loop at four. The public dispatcher subsequently truncates the effective proposal list to the individual lane's requested limit. The `draft` clock includes internal work spent on those discarded tail proposals. Only the returned list goes to target verification or contributes to effective proposal counters. The verifier checks emitted tokens against that lane's accepted proposals and target correction or bonus.

The target processes prompt chunks for all lanes in one call. Its generation batches place each lane's anchor and proposals in contiguous rows for stock speculative processing. Each lane maintains an independent prefix and rolls back rejected positions in both its contexts. Stock llama.cpp chooses the microbatches inside those calls, including any subdivision when active lanes have unequal tail lengths.

## Build

Use the draft library directory from the pinned benchmark workspace for both arms. One binary supports the single-sequence preflight and all parallel jobs. Build it to a new path until the active campaign releases its binaries.

```sh
"$STOCK/build.sh" "$LLAMA" "$WORK/draft" "$OUTPUT"
```

In an exported protocol directory, point `LWIE_SRC` at a checkout containing the pinned `benchmarks/adapters` files. The script checks their Git object IDs and the stock llama.cpp source revision before linking. It uses the supplied library directory as its runtime search path.

## Verification commands

Set `STOCK` to this directory and run from the LWIE repository root. The first command uses synthetic observations. The second reads saved observations and the independent token files named by the off-arm job. Neither command starts an adapter or opens model weights.

```sh
PYTHONPATH="$PWD" python3 -B -m unittest discover -s "$STOCK"
PYTHONPATH="$PWD" python3 -B "$STOCK/check_parallel.py" off-job.json off.jsonl mtp-job.json mtp.jsonl
```
