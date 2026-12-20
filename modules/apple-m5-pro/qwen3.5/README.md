# Qwen3.5 on Apple M5 Pro

See the [development guide](DEVELOPMENT.md) for tests and acceptance.

The [compute library](compute/README.md) specializes the 9B text trunk for GGUF v3 with Q8_0 matrices and F32 scales. It binds 427 tensors across 32 layers. Three recurrent mixers and one attention layer form each group of four. The loader also validates a complete optional 15-tensor prediction head. Regular generation uses the trunk.

The first device target is Apple M5 Pro with Metal TensorOps. OmniCoder-9B Q8_0 supplies the primary verification case. A separate Qwen3.5-9B file has a compatible trunk and an extra head. Its runtime validation remains pending.

The [native module](plugin/README.md) exposes the compute library to the SDK.
