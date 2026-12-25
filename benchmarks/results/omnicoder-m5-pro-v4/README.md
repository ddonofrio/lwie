# Qwen3.5 beside llama.cpp, measured again

This folder holds the third OmniCoder-9B Q8_0 study on Apple M5 Pro. It measures the current LWIE and stock llama.cpp side by side at every point of the earlier studies: 10K to 110K prompts, one to eight simultaneous requests, and multi-token prediction (MTP) off and on. [Issue #210](https://github.com/ddonofrio/lwie/issues/210) defines the request.

**State.** Prepared, with nothing measured. The run waits for the measuring rule that keeps the GPU clock comparable between processes.

- [Method](method.md): what runs, in which order and from which starting condition
- [Reproduction](reproduce.md): the commands for the device run and the offline rebuild
- [Maintenance](DEVELOPMENT.md): how to change and test the scripts
- [STOCK-03](../../../.agents/investigations/stock-03.md): the journal entry
