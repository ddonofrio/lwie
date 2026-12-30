# Dense products of Qwen4 with a whole head in each threadgroup

[heads.diff](heads.diff) is the program behind the times of 29 December 2026 in [QWEN4-73](../../../.agents/investigations/qwen4-73.md), which holds the figures. The change is an experiment and is not in the library. It adds the mode `heads` to `dense_time`, the grids that it times, and a test that they keep every bit.

It applies to `e6146c74`. The run used commit `958f0dca`, which is that commit with this change and a change to the [fidelity script](../../fidelity.py) that does not touch the times. That commit is no longer on a branch. The maintainer keeps it in a bundle.

```sh
git switch --detach e6146c74
git apply heads.diff
cd modules/apple-m5-pro/qwen4/compute
cargo test --release --locked --test dense_product
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf heads > heads.tsv
```

Copy `heads.diff` out of the checkout before the first command, because `e6146c74` does not have it.
