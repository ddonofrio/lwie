# Join the kernels of a Qwen4 prompt's recurrent state

Date: 2026-12-25

The form that brings the recurrent state of a prompt near Splash's time, `state_rounded`, keeps keys and values in BF16, and a second fidelity run left a small loss open ([issue #191](https://github.com/ddonofrio/lwie/issues/191)). A new form, `state_joined`, keeps two FP16 parts of each key and gains nearly as much ([QWEN4-76](../investigations/qwen4-76.md)). It is off.

- **Two kernels in place of four.** One makes the keys and queries of a block and solves it. The scan makes its values and its output rows, so neither they nor the factors go through memory.
- **Result.** The first token comes 6.4% sooner at 4,000 tokens and 7.3% at 32,000. The state alone takes 103 ms for 4,096 tokens, against 232, and 99 since its lanes pass the products of the values on.
- **Exactness.** Its state is 5.0 units of 2^-24 from f64, where the default is 4.2 and `state_rounded` 34,814. It changes bits, so the maintainer decides whether it becomes the default.
- **One barrier for two blocks lost**, and is not in the code.

Validation: the tests of the prompt on the Mac mini, the usual fidelity gate, and Clippy on Linux and for the Mac target. Open work: the gate after 8,000 and 32,000 tokens, and about 7 ms a chunk of its scan with no known cause.
