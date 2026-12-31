# First build and checks of the token scores on the Mac

The [device code](../../../modules/apple-m5-pro/qwen3.5/plugin/README.md#token-scores) of [SIGNAL-01](../signal-01.md) was written on Linux. **Nothing of it has been linked or run on an Apple M5 Pro yet.** This page takes it from the first build to the measurement of ordinary requests. Follow the steps in order, and keep every output in `$WORK`. The times below are estimates, because no step has run yet.

**Steps 1 to 5 come before the recorded runs of the experiment, about 40 minutes. Step 6 comes before a merge to `main` and is not needed to record the runs:** the experiment uses the build of this branch, and `main` stays as it is.

| Step | Shows | About |
| --- | --- | --- |
| [1](#1-prepare) | The Mac is free and both trees are there | 5 min |
| [2](#2-build) | The code compiles and links, and the tests without a model pass | 10 to 20 min |
| [3](#3-rows-of-scores) | The rows are exact, and the step that they share still serves the rule | 10 min |
| [4](#4-requests-through-the-sdk) | Asking changes nothing else, and both signals are sound | 10 min |
| [5](#5-one-request-through-http) | The values reach a client | 5 min |
| [6](#6-ordinary-requests-are-as-fast-as-before) | Before a merge only: a request that asks for nothing is the same and as fast | 50 min with the build of the control |

**The tolerance of step 4 is fixed before the run.** A reply that was written after a long prompt is read again in plain steps, and the two values of a token are close but not equal. [The check](../../../sdk/examples/token_scores.rs) holds in `NEAR` a median of 0.02 nats and 0.5 nats for the farthest token, set on 2026-12-31 before any run, and tighter than the 0.05 nats that the analysis of the recordings allows. Leave them alone after the run: a result outside them is reported, and the maintainer decides.

## 1. Prepare

The Mac is on mains power in High Power. `sudo -n true` works. The model has its [prediction head](../../../modules/apple-m5-pro/qwen3.5/plugin/README.md#multi-token-prediction) `nextn-only.gguf` beside it. No other program works hard, and this prints nothing:

```sh
pgrep -fl 'lwied|splash|llama|battery|versus|steady|cargo'
```

Set `REPO` to a checkout of the branch under review. The control is the commit of `main` that the branch starts from. Steps 2 to 5 need it only when a failure asks for a comparison, so step 6 makes it.

```sh
export REPO=/path/to/lwie MODEL=/path/to/omnicoder-9b-q8_0.gguf
export WORK=$HOME/lwie-signal-01 CONTROL=$HOME/lwie-signal-01-control
unset CARGO_TARGET_DIR LWIE_MODULE_PATH LWIE_PROFILE_DIR LWIE_PROMPT_FORMS LWIE_KEEP_RESIDENT_SECONDS
alone() { lockf -kt 0 "/private/tmp/lwie-native-$UID.lock" /usr/bin/caffeinate -i "$@"; }
set -o pipefail
mkdir -p "$WORK"
git -C "$REPO" status --short; git -C "$REPO" rev-parse HEAD | tee "$WORK/candidate"
```

**Passes when** `status` prints nothing, so that the commit names the code. **Otherwise** commit first.

## 2. Build

```sh
cd "$REPO"
./scripts/check 2>&1 | tee "$WORK/check.txt"
cargo build --release --locked --workspace --examples --lib --bins 2>&1 | tee "$WORK/build.txt"
```

**Passes when** `check` ends with status zero and the build ends with `Finished`.

- *A Rust error in `native_sampling.rs`, `sampling_check.rs` or `metal.rs`:* a mistake of this change. Linux checked the types against a stand-in for the Apple tools. Fix it and start this step again.
- *An error of the linker, of Clang or of a shader:* make and build the control as step 6 shows. If it fails too, the cause is the Mac's tools, and the [installation guide](../../../docs/install.md#troubleshooting) helps. This change has no Objective-C and no shader.

## 3. Rows of scores

```sh
cd "$REPO/modules/apple-m5-pro/qwen3.5/compute"
export LWIE_TEST_GGUF=$MODEL
for check in \
  sampling_scores_equal_the_rows_of_a_pass \
  sampling_top_candidates_equal_the_full_scores \
  exact_prompt_forms_leave_the_same_bits_before_a_draw_and_under_a_rule \
  an_exact_end_is_as_near_to_plain_steps
do
  alone cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture || break
done 2>&1 | tee "$WORK/rows.txt"
```

**Passes when** each check prints `1 passed` and the first also prints 78 lines `SAMPLING_SCORES prompt=...` and then `SAMPLING_SCORES failures=0`. The other three use the device step that `scores` now shares with the rule of a declared output.

- *`the row differs from the pass's` or `a score of the pruned selection differs`:* the values are wrong. Stop, and let no request use them. Note the prompt, sampler and step of the first line. If only the prompt of 3,100 IDs fails, suspect the reader that a session with a head takes from position 3,000.
- *`the row is not complete`:* the cutoff did not reach every token. Compare the state that this step finds with the one that `every_score` finds under a rule.
- *`reading the scores changed the reply` or `took device memory`:* the method leaves something behind. Stop.
- *`the rows of a reply that is read again differ`:* the read side depends on the way to a position. Only the claim of equality for short prompts falls. Report it.
- *One of the other three fails:* make the control as step 6 shows and run it there. If it passes there, the shared step changed. Stop.

## 4. Requests through the SDK

```sh
cd "$REPO"
export LWIE_MODULE_PATH=$REPO/target/release/liblwie_module_qwen35.dylib
alone target/release/examples/token_scores "$MODEL" 2>&1 | tee "$WORK/requests.jsonl"
alone target/release/examples/token_scores "$MODEL" plain 2>&1 | tee "$WORK/requests-plain.jsonl"
unset LWIE_MODULE_PATH
```

**Passes when** both end with `{"failures":[]}`, and the first has `"drafted":true` in its `asking` lines. `median_nats` and `most_nats` in the `read again` lines say how close the two signals are. Copy them into the entry, passed or not. In the `chat` line, `phases` should show `thinking` and `text`, and in the `tool` line `calls` should be 1. If the model wrote no call there, step 5 or a run of the harness has to show the phase `tool_call`.

- *`first other token at`, only without `plain`:* the reply with drafts parts from plain steps. The scores are not the cause. Repeat it in the control, made as step 6 shows, with `mtp_head` off and on. If it parts there too, an asking request gives a reply that the module can also give, but not the one that the ordinary request gives. Record it as a limit of the experiment.
- *`first other token at`, with `plain` too:* asking changes the reply. Stop.
- *`other drafts after`, `other device memory after` or `the request after`:* asking leaves something for the next request. Stop.
- *`first wrong one`:* a record does not belong to its token. Read that record in a request of its own, and compare its row with step 3.
- *`read again ... nats apart`:* for 12 tokens the two have to be equal, so step 3 has a gap. For 600 tokens the tolerance was wrong or the values are. Report the numbers, keep the tolerance and ask the maintainer.
- *No line for minutes:* reading a prompt takes one step and one row for each token, about 35 to 40 ms by estimate. The first text has about 1,000 tokens.

## 5. One request through HTTP

```sh
export LWIE_HOME=$(mktemp -d "$HOME/.lwie-check.XXXXXXXX")
target/release/lwie -m "$MODEL"      # Ctrl+C after Ready. The service stays.
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"omnicoder-9b","messages":[{"role":"user","content":"Name a moon of Jupiter."}],
  "logprobs":true,"top_logprobs":3,"lwie_prompt_logprobs":true,"max_tokens":40,"seed":7}' \
  | tee "$WORK/http.json" | python3 -m json.tool | head -60
target/release/lwie stop
rm -r "$LWIE_HOME"; unset LWIE_HOME
```

**Passes when** `choices[0].logprobs.content` holds one item for each of `usage.completion_tokens`, each with `lwie_rank`, `lwie_entropy`, `lwie_margin` and `lwie_phase`, and `lwie_prompt_logprobs` holds one value less than `usage.prompt_tokens` in each column.

- *HTTP 400 that names `token-scores`:* the service loaded an older module. Check that the library beside `lwied` is the one of step 2.
- *Any other error:* step 4 passed the same request without HTTP, so look in the daemon.

## 6. Ordinary requests are as fast as before

[The timer](off_path.py) serves six requests twice in each process: prompts of about 3,000 and 9,000 tokens, greedy and sampled, with replies of up to 512 tokens and no field for scores. It takes four processes of each build in the order `ABBA BAAB` on the [steady testbed](../../../benchmarks/steady.md), and compares the second pass alone. The first command gives the control on both sides, which is the noise of the method.

```sh
git -C "$REPO" worktree add --detach "$CONTROL" fb37050
(cd "$CONTROL" && cargo build --release --locked --workspace --examples --lib --bins) 2>&1 | tee "$WORK/build-control.txt"
cd "$REPO"
alone python3 -B .agents/investigations/signal-01/off_path.py "$WORK/aa" "$MODEL" "$CONTROL/target/release" "$CONTROL/target/release"
alone python3 -B .agents/investigations/signal-01/off_path.py "$WORK/ab" "$MODEL" "$CONTROL/target/release" "$REPO/target/release"
```

Each process prints a line, and `result.json` holds the comparison. **Passes when**, in `ab`,

1. `same_replies` is true: the same token IDs, bytes, ends, draft counts and device memory in both builds, and
2. `resolved` is false for `first_token_s` and `tokens_per_s`, with ranges like those of `aa`. The difference is then inside the range of equal runs. Report it with both ranges and with `refused`, under the condition "fan at its maximum, High Power".

A pass says that no difference above that range exists. It does not say that the speeds are equal.

- *`refused:` before a run, or a run with `"accepted": false`:* the reason names the condition. The timer repeats a refused run up to three times. Cure the cause and start a new session in a new folder.
- *`other_replies` names runs:* each one lists the pass, the request and the fields. If `aa` has them too, the control does not repeat itself, and the comparison needs other requests. If only `ab` has them, the fast path changed. Stop.
- *`resolved` is true and `aa` is level:* repeat `ab` once. A slowdown that comes back in the same direction blocks the merge. Read the difference of the two builds in `State::run` first.
- *`resolved` is true in `aa`:* the session is too noisy. Find the other work and measure again.

## Afterwards

```sh
git -C "$REPO" worktree remove "$CONTROL"    # if step 6 or a failure made it
```

Put the results, the refused runs and the skipped steps into [the entry](../signal-01.md), with the commit in `$WORK/candidate`. Correct every sentence that says the code has not run: in the [service guide](../../../daemon/README.md#token-scores), the [module guide](../../../modules/apple-m5-pro/qwen3.5/plugin/README.md#token-scores) and this page. Remove `busiest`, `disturbing` and `engines` from the records of the testbed before you publish them.

**Still open after this page.** The [plan](lwie-export-path.md) also names a comparison of the read values with llama.cpp on a known text of about 3,000 tokens. It needs a pinned build and its own tolerance, agreed first.
