# Build and test the SDK on Windows

[Development log](README.md) · [Windows guide](../../docs/windows.md)

## Motivation

The [design of the first NVIDIA module](https://github.com/ddonofrio/lwie/issues/299) needs the module interface and the SDK on native Windows. This is the first ticket of its table.

## Change

- The checkpoint reader has one function that [reads at an offset](../../modules/checkpoint/src/position.rs), with the standard library's call for Unix and for Windows. macOS and Linux make the same call as before.
- The tests of the checkpoint reader write with a seek, and mark their files as sparse on Windows. NTFS would otherwise reserve the whole length of a model for each.
- The [benchmark adapter](../../sdk/examples/benchmark.rs) reads `QueryPerformanceCounter` on Windows and names the clock that it used. Its existing test had a compile error that the ordinary test command does not reach, and it compiles now.
- One test of the Qwen3.5 plugin creates a symbolic link and runs only on Unix.
- The [Windows guide](../../docs/windows.md) has the tools, the checks that pass and the parts that remain.

## Validation

Before the change, on Windows 11 build 26300.10251, the SDK example failed for `clock_gettime` and the checkpoint reader for `std::os::unix`. The test of the offset reads was written first and failed without the function.

The guide records the results after the change. macOS and Linux have not run it. Nothing was measured.

## Open work

`control`, `lwied`, `lwie-cli`, `lwie-fan` and the Qwen4 library use Unix interfaces and do not compile on Windows. The launcher and its two tests need a shell.
