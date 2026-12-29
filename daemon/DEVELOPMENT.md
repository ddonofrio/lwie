# Developing the daemon

Read the [service guide](README.md) and [repository workflow](../DEVELOPMENT.md). Keep the native engine on its owner thread. Hand it a complete request once. Tokens travel through a bounded queue, and the outcome travels apart from them through `done`, so the worker never waits for a client and a full queue keeps the outcome. Keep HTTP, access policy, scheduling and terminal control in this component. Set the kind of a failure where it starts, with `worker::Failure`. An SDK or module error brings its own kind as a `lwie::Fault`, and `Failure` takes it over. Routes read the kind, and no code reads the text of an error to choose a status. Check permission before reading model state or opening a stream.

Run `cargo test -p lwied` and `./scripts/check`. The [integration suite](../scripts/service_test.py) uses a private directory, a random loopback port and an explicit fixture library. Check authentication, reload and persistence, embeddings on both listeners, startup ownership, model replacement, disconnects, split UTF-8, usage, finishing and shutdown.

Run the real local client on the supported device separately. Match inputs, token IDs, bytes and timings against the [module criteria](../modules/DEVELOPMENT.md). Record client-observed latency including serialization, queueing and transport. Report the first emitted token and subsequent generation separately.

## Replay a loaded request

Build the release service, load the matching GGUF, and retain the model settings from `lwie export`. Use the same context, input IDs, output budget and greedy selection as the reference. Set `LWIE_API_KEY` for protected inference. Provide JSON arrays of input and expected output IDs and a raw reference file containing the exact decoded output.

```sh
python3 -B scripts/replay.py --model omnicoder-9b \
  --prompt "$INPUT" --expected "$GOLD" --bytes "$REFERENCE"
```

Run on a freshly loaded, idle model. The two visits exercise initial state and native reset. The client starts a fresh connection for each request. Its clock runs from before JSON encoding through receipt of the final SSE marker. Each token timestamp follows client decoding of its event. Compare client and server intervals separately. The detailed stream includes a token ID on every event, including empty text fragments. Report these as timings of this instrumented interface.

The [script](../scripts/replay.py) verifies every ID, output byte, usage count and stream terminator. Each output record contains elapsed time, relative token timestamps, output digests and server timing. Keep the records and workload files in local evidence storage.
