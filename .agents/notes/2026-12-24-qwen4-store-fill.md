# Write the trial for the fill of the Qwen4 expert store

[Issue #108](https://github.com/ddonofrio/lwie/issues/108) asks why swap grew when the hold tool filled more than 8,866 expert slots. That cap is in [the memory plan](../../modules/apple-m5-pro/qwen4/compute/README.md#memory-plan).

[QWEN4-30](../investigations/qwen4-30.md) now lists the causes against the logs of the first runs. The arms that held were filled faster than those that failed, so speed is not the cause. Two causes lie in the tool itself. It read spans that do not start on a page, and such reads left more than half of their bytes in the file cache. It also filled the whole store before the device used any of it, and the system compressed 10 to 11 GB meanwhile. The engine's own store does neither.

[The hold](../../modules/apple-m5-pro/qwen4/compute/examples/hold_memory/main.rs) can now fill that store, change one cause at a time, and set the file cache before the run. It samples memory ten times a second from the start of the fill. [The trial](../../modules/apple-m5-pro/qwen4/compute/examples/hold_memory/trial.sh) runs the arms in two orders and names the programs whose memory is compressed or swapped.

An earlier claim is withdrawn: the first runs do not show that a new store is resident before its first command, because the tool asked for residency just before and did not time it.

The trial has not run, and the cap stays.
