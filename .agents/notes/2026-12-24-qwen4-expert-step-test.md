# Weigh the shared expert in the device test of the Qwen4 expert step

Date: 2026-12-24

The device test of the expert step could not see an error of the shared expert. Its random weights in Q8_0 were about 30 times smaller for each matrix than those of the chosen experts, so its output vanished in the sum. In the emulator, a kernel that gave zeros for half of its rows passed. The work on [issue #139](https://github.com/ddonofrio/lwie/issues/139) found this.

Its weights now have a larger scale, and the same fault fails in the first case. The rows of the second block are also alike, so that some experts get more than 8 rows, which take a second tile. The kernels are unchanged. The version moves to `0.19.1-alpha`.
