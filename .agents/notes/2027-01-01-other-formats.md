# Load MLX models and original weights without converting them

The maintainer asked that LWIE load MLX models and other popular formats directly. The philosophy stays that GGUF is enough, because the engine can arrange the weights in memory itself and a new file format only moves that work to the user. The other formats are accepted to make the user's life easier. [The guide](../../modules/checkpoint/README.md) says so.

Model files are opened only in LWIE. LittleWhale talks to a service over HTTP and opens none, so nothing changed there.

[A new crate](../../modules/checkpoint/README.md) reads a folder of safetensors as if it were the GGUF that the Qwen3.5 module loads. It makes the bytes of each tensor when they are read, so the compute library did not change. The module opens either source, a profile can name fingerprints of its model in other formats, and the CLI finds folders after every GGUF. The script of the prediction head takes a folder.

Checked on Linux with the published files, on 1 January 2027:

- OmniCoder-9B in BF16 gave the bytes of its Q8_0 GGUF in all 427 tensors, except two FP32 numbers of `ssm_a`. They differ in the last bit, because PyTorch's exponential is not always the nearest number. The tokenizers are equal.
- The MLX conversions of Qwen3.5-9B with 4 and 8 bits have equal tokenizers to Unsloth's Q8_0 GGUF, and every tensor is near its counterpart: within 11.5% and 1.3%.
- A quantized MLX model is rounded a second time, and the guide gives the distance. The maintainer decides whether that is acceptable.

The Mac has not run any of this. [FORMAT-01](../investigations/format-01.md) holds what is left.
