# Developing the Qwen3.5 entry point

Follow [the module guide](../DEVELOPMENT.md). Run `cargo test -p lwie-module-qwen35` from the root, then verify the release library through the SDK. Keep one synchronous request inside the library from prefill to completion. The session owns all model state. Validate settings and token budgets before starting work on the device.

## Check the token scores

Run the check of [the rows](../compute/DEVELOPMENT.md#check-the-token-scores) first. Then, from the root on an idle Apple M5 Pro with the prediction head beside the model:

```sh
cargo build --release --locked -p lwie-module-qwen35 -p lwie --lib --example token_scores
target/release/examples/token_scores "$MODEL"
target/release/examples/token_scores "$MODEL" plain
```

[The example](../../../../sdk/examples/token_scores.rs) compares requests with and without scores, and values of generated tokens with those of the same tokens read again. Require `{"failures":[]}` at the end of both runs. `plain` leaves the head out: a reply that differs only without it points at the drafts, and one that differs in both at the scores. Agree on the tolerance `NEAR` before a run. **Neither run has happened yet.** [The runbook](../../../../.agents/investigations/signal-01/device-runbook.md) says what each failure means and how to time requests that ask for nothing.
