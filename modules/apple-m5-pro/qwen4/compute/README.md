# Qwen4 compute library

See [development](DEVELOPMENT.md) for the checks. This private Rust package holds the parts of the Qwen4 module that need no device.

- [The reader](src/gguf.rs) opens both files of the model from the path of the first. It bounds the metadata and every tensor span.
- [The binder](src/qwen4.rs) matches the metadata and each tensor with the supported file. It returns the trunk and the prediction block as separate groups.
- [The decoders](src/decode.rs) turn stored blocks into f32. They are the scalar reference for device kernels.
- [The reference](REFERENCE.md) runs the trunk and the prediction block in f32 on the CPU and records their logits, routing and hidden rows. It is for comparisons, not for serving.
- [The expert layouts](src/expert.rs) and [the expert pass](src/expert_pass.metal) are the candidates of [a measurement](../expert-pass.md). No engine uses them yet.
- [The routing tools](src/routing/mod.rs) measure how concentrated the recorded expert routes are and [replay them](src/routing/store.rs) against a store with fewer slots than experts. The [routing note](../routing.md) explains the report.
- [The head bounds](src/head.rs) are an offline study of [the output head](../head.md): which rows can be among the 20 best tokens.

## Two files

The first file ends its name with `-00001-of-00002.gguf`, and the second ends it with `-00002-of-00002.gguf` in the same folder. The rest of the name is free. A symbolic link to the first file also works, with the second beside the link or beside its target. Both files declare `split.no`, `split.count` and `split.tensors.count`, and the reader checks the three in each. The second file holds one tensor, the n-gram table.

## What the binder accepts

The tables in [the binder](src/qwen4.rs) are the specification. Blocks 0 to 39 are the trunk, with full attention in every fourth block and recurrent mixers in the others. Block 40 is the model's own prediction block. The supported file includes it, and the binder requires it.

The error names the first missing, extra or different tensor or key with the value expected. The arrays of the n-gram hash and the per-layer lists are checked for length and kept as they are.

## Block formats

| Format | Values per block | Bytes per block | Block, in stored order |
| --- | ---: | ---: | --- |
| F32 | 1 | 4 | the value |
| F16 | 1 | 2 | the value |
| BF16 | 1 | 2 | the value |
| Q8_0 | 32 | 34 | scale, 32 codes |
| IQ4_NL | 32 | 18 | scale, 16 bytes of 4-bit codes |
| IQ4_XS | 256 | 136 | scale, 2 + 4 bytes of 6-bit multipliers, 128 bytes of codes |
| Q4_K | 256 | 144 | scale, minimum, 12 bytes of 6-bit multipliers, 128 bytes of codes |
| Q5_K | 256 | 176 | as Q4_K, with 32 bytes of fifth bits before the codes |
| Q6_K | 256 | 210 | 128 bytes of low bits, 64 of high bits, 16 multipliers, scale |

Scales and minimums are F16. [The reference and its license](THIRD_PARTY_NOTICES.md) come from llama.cpp.
