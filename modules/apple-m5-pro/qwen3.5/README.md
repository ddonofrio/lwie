# Qwen3.5 on Apple M5 Pro

See the [development guide](DEVELOPMENT.md) for tests and acceptance.

The [compute library](compute/README.md) specializes the 9B text trunk for GGUF v3 with Q8_0 matrices and F32 scales. It binds 427 tensors across 32 layers. Three recurrent mixers and one attention layer form each group of four. The loader also validates a complete optional 15-tensor prediction head. The [native module](plugin/README.md#multi-token-prediction) drafts with that head by default when its file is beside the model.

It also takes the same model as [a folder of safetensors](../../checkpoint/README.md), from MLX or with the original weights.

The first device target is Apple M5 Pro with Metal TensorOps. OmniCoder-9B Q8_0 supplies the primary verification case. The [verified Qwen3.5 prediction head](../../../benchmarks/omnicoder-mtp.md) supplies 15 additional tensors for drafting with OmniCoder. Loading the entire Qwen target remains a separate device check.

The [native module](plugin/README.md) exposes the compute library to the SDK.

See [paired generation defaults](compute/README.md#paired-generation-defaults) for how two sequences share the first projection cache and when the recommended sampler uses five-bit vocabulary pruning.
