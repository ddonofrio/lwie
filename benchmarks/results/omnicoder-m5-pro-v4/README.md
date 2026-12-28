# Qwen3.5 beside llama.cpp, measured again

This folder holds the third OmniCoder-9B Q8_0 study on Apple M5 Pro. It measures the current LWIE and stock llama.cpp side by side at every point of the earlier studies: 10K to 110K prompts, one to eight simultaneous requests, and multi-token prediction (MTP) off and on. [Issue #210](https://github.com/ddonofrio/lwie/issues/210) defines the request.

**State.** Both rounds ran on 26 December 2026 at `a79cfe8e`, LWIE 0.41.0-alpha: 166 processes, with none refused by the [steady testbed](../../steady.md). Several requests with MTP on ran again on the same day through the [joint pass](method.md#several-requests-at-once). LWIE 0.49.0-alpha gave the points of [one to eight requests of 10K](report.md#several-requests-measured-again) on 27 and 28 December. The code of the Qwen3.5 engine is the same from that version to 0.58.5-alpha. The [report](report.md) holds every value. The Qwen3.5 engine and the SDK are the same from that commit to 0.46.1-alpha.

- [Report](report.md): the comparison, its repeatability and the state of the machine
- [Method](method.md): what runs, in which order and from which starting condition
- [Reproduction](reproduce.md): the commands for the device run and the offline rebuild
- [Maintenance](DEVELOPMENT.md): how to change and test the scripts
- [STOCK-03](../../../.agents/investigations/stock-03.md): the journal entry
