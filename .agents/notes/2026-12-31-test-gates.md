# Compile the Qwen3.5 tests with fewer features, and hold a reader in a Qwen4 test

## Problem

The tests of the Qwen3.5 engine did not compile with the feature `mtp` alone or with `mtp,sampling`: two of them use the wide plan of the prompt path, which needs another feature. The library itself compiled. The checks compile only the default set on the Mac.

A test of the Qwen4 expert read-ahead depended on the order of two threads ([issue #344](https://github.com/ddonofrio/lwie/issues/344)). It asks for an expert and then leaves, and expects no answer. A needed read passes a closed gate, so on a slow machine the read could end first.

## Change

- The two tests of [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) and the recorder that they share need both features.
- [scripts/check](../../scripts/check) compiles the tests with the two smaller sets on the Mac.
- The [read-ahead test](../../modules/apple-m5-pro/qwen4/compute/tests/expert_ahead.rs) holds the only reader thread with the end of another read until the block has left.

No engine code changes.

## Validation

Both sets and the default one compile. The read-ahead test passed 300 of 300 runs alone and 300 of 300 with 40 busy processes on the Mac. The full check passes.
