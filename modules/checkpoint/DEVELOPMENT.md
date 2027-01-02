# Developing the checkpoint reader

Follow the [module workflow](../DEVELOPMENT.md). The crate reads files and makes bytes. It knows no GPU, and its tests run on every system.

```sh
cargo test --locked -p lwie-checkpoint
```

[The tests](tests/folder.rs) write sparse folders with the full directory of the model and a few numbers that say where they come from. On Windows the tests mark the files as sparse with `fsutil`, so the temporary folder has to be on NTFS. The GGUF reader and the binder of the [compute library](../apple-m5-pro/qwen3.5/compute/README.md) have to accept the result.

## The rule

`qwen35.rs` does what llama.cpp's converter does, in the same order, and `quantize` follows `quantize_row_q8_0_ref`. Three steps are easy to miss:

- The checkpoint groups the value heads of a recurrent layer by key head. The GGUF has the first value head of every key head, then the second. Rows of five tensors, elements of two and columns of one change their place.
- The original stores most norms less one. MLX adds the one when it converts. The shape of the convolution's kernel tells the two forms apart, as in MLX's own loader.
- `ssm_a` is `-exp(A_log)`.

## Compare with a published GGUF

This reads every byte of a folder and of the GGUF of the same model, 28 GB for OmniCoder-9B. Both tokenizers have to be equal too.

```sh
LWIE_TEST_CHECKPOINT=/path/to/OmniCoder-9B LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf \
  cargo test --locked --release -p lwie-checkpoint --test published -- --ignored --nocapture
```

Require equal bytes in every tensor but `ssm_a`. There the exponential of PyTorch misses the nearest FP32 by one step now and then, and the test allows that step. Set `LWIE_TEST_ROUNDED=1` for a quantized MLX folder. The test then requires that every tensor is near the one of the GGUF, which a wrong row, column or offset would not be.

## Add a published model

Print the fingerprint of the folder and add it to `checkpoints` in the [profile](../../profiles/DEVELOPMENT.md) of the model. Check that its chat template is the one of the profile.

```sh
cargo run --release --locked -p lwie-checkpoint --example fingerprint -- /path/to/folder
```

## Check on the Mac

Nothing here measures the device. Before a release, load OmniCoder-9B from its folder and from its GGUF on an idle Apple M5 Pro, with the prediction head in both folders. Require equal greedy replies, and record the load time and the memory of each. Then load one MLX model of 4 bits and one of 8, and read their replies.
