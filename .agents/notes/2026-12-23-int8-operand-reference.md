# Add the scalar reference for int8 prompt operands

The [prefill note](../../modules/splash/prefill.md) of the [Splash study](2026-12-23-splash-study.md) plans prompt products that read int8 operands on both sides. Its first step needs no device: a [scalar reference](../../modules/apple-m5-pro/qwen3.5/compute/src/int8_operands.rs) that rounds activations to int8 with one scale per 64 inputs and folds the int8 Q8_0 product per block. The device kernels will compare against it. No execution path calls it.

Validation: the seven unit tests pass on Linux in a scratch crate that holds the module and `q8.rs`. The macOS check runs them in the compute library. No device run applies, since execution paths are unchanged.
