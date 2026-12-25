# Lift the cap on the Qwen4 expert store

[Issue #108](https://github.com/ddonofrio/lwie/issues/108) asked why swap grew when the hold tool filled more than 8,866 expert slots. [The memory plan](../../modules/apple-m5-pro/qwen4/compute/README.md#memory-plan) stopped there.

The tool wrote the whole store from the processor before the device used any of it. Metal had not wired that memory yet. With a full file cache, the system compressed up to 12 GB of it and pushed other programs to swap. This happened in both rounds of the trial, also at a size that had held before. The engine's own store never did it, because the device writes each part as it fills. Reads of whole pages, the other suspect in the tool, changed nothing.

The engine's store then held 9,349 slots at an empty context and 8,500 at 131,072 tokens for ten minutes each, with swap level. The cap is gone, and the process gets 100 MB of the plan in place of 500. The plan now gives 9,375 and 8,526 slots, for the same bytes.

[The hold](../../modules/apple-m5-pro/qwen4/compute/examples/hold_memory/main.rs) now fills the engine's store, samples memory from the start of the fill, and can set the file cache before the run. [The trial](../../modules/apple-m5-pro/qwen4/compute/examples/hold_memory/trial.sh) has the arms that told the causes apart. [QWEN4-30](../investigations/qwen4-30.md) has the figures. It also withdraws the claim that the first turn had shown a new store to be resident before its first command: the tool did not time its request for residency.

The footprint of the whole engine is still to be read in its own runs.
