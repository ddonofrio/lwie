# Other formats: MLX and safetensors

See [development](DEVELOPMENT.md) for the tests and for adding a model.

**LWIE's philosophy is that it should not really need any format other than GGUF.** A GGUF already carries the weights. Arranging them in memory the way the engine wants is cheap local work at load time, and the engine runs on a machine that has the power to do it. Inventing another file format so that it can be mapped into memory, and making every user convert and rewrite a whole model for that, pushes onto the user a cost that the engine can absorb. The engine should do more of the work, and the user less.

**To make your life easier, LWIE accepts other formats all the same, and loads them directly.** Use the model you already have. The engine reads it and lays it out in memory itself. There is no conversion step, and nothing is written to disk.

```sh
lwie -m ~/Models/Qwen3.5-9B-MLX-4bit
```

Name the folder that holds `config.json`, `tokenizer.json`, `tokenizer_config.json` and the `.safetensors` files. A name also finds it in the [usual libraries](../../cli/README.md#local-lookup), after every GGUF. The SDK and the HTTP service take the same path.

## What loads

The [Qwen3.5 module](../apple-m5-pro/qwen3.5/README.md) computes with Q8_0 matrices, so every format becomes Q8_0 in memory. These folders have a [profile](../../profiles/README.md).

| Folder | Weights | What the engine computes with |
| --- | --- | --- |
| [Tesslate/OmniCoder-9B](https://huggingface.co/Tesslate/OmniCoder-9B) | Original, BF16 | **The weights of its Q8_0 GGUF** |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Original, BF16 | Q8_0 by the same rule |
| [mlx-community/Qwen3.5-9B-MLX-bf16](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-bf16) | MLX, BF16 | Q8_0 by the same rule. MLX has rounded the norms to BF16 |
| [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-8bit) and [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-8bit), 8 bits | MLX, quantized | **Rounded a second time** |
| [mlx-community](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) and [lmstudio-community](https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-4bit), 4 bits | MLX, quantized | **Rounded a second time** |

Affine MLX matrices of 2, 3, 4, 5, 6 and 8 bits load, mixed in one model too, and so do F16 and F32 weights. Another conversion of Qwen3.5-9B needs its fingerprint in a profile, as another GGUF does.

## Quantized MLX models are rounded again

MLX stores `scale × code + bias` for each group of 64 weights. Q8_0 stores `scale × code` for each block of 32, without a bias. One does not hold the other exactly, so LWIE decodes the MLX weights and quantizes them to Q8_0. Each weight moves by at most half a step, about 1/254 of the largest weight of its block. The engine therefore does not compute with exactly the numbers that MLX computes with, and a reply can differ.

This is how far the matrices are from the original weights of Qwen3.5-9B, as a relative RMS distance over the first 512 rows of six matrices:

| Weights | In MLX | In LWIE |
| --- | ---: | ---: |
| Original, as Q8_0 | | 0.5% to 0.7% |
| MLX, 8 bits | 0.7% to 0.9% | 0.9% to 1.2% |
| MLX, 4 bits | 9.2% to 11.0% | 9.2% to 11.0% |

The second rounding adds little. A model of 4 bits keeps the precision of 4 bits, and takes the memory and the speed of Q8_0 once it is loaded. **For the best result use the GGUF or the original weights.** The program shows `Q8_0 made from MLX 4-bit` at load, and the SDK reports `artifact.rounded_again`.

## What is different from a GGUF

- **Loading takes longer.** The engine reads and converts every weight each time. The speed of a loaded model does not depend on the format.
- **About 1.1 GB more memory.** The token table of a GGUF stays mapped from the file. Here it is made in memory, and stays there.
- **Drafting needs the prediction head** as always. [The script](../apple-m5-pro/qwen3.5/plugin/README.md#multi-token-prediction) takes the folder, and writes the head inside it. The head inside Qwen's own folder is not read yet.
- **Images.** The vision part of a folder is left out, as the module generates from text.

## Identity

A GGUF is identified by its header. A folder is identified by its tokenizer, its chat template, every tensor with its format and the first 4 KiB of each tensor, because two fine-tunes of a model can have equal headers. The names and the number of the files do not count. The fingerprint is not a checksum of the weights.

## What does not load

LWIE refuses these. For a quantization with a name, such as AWQ or FP8, the error says which one it found.

| Format | Downloads | Why |
| --- | ---: | --- |
| AWQ | 293 K | Integers with their own packing. They can follow the way of MLX |
| AutoRound, GPTQ | 138 K | The same |
| FP8 | 57 K | Another number format with a scale |
| MLX `nf4`, `mxfp4`, `mxfp8` | | Other numbers than the affine ones |
| PyTorch `.bin` and `.pth` | | A pickle can run code when it is read. The same models are published as safetensors |
| GGUF of other types, such as Q4_K_M | 4,928 K for all types | The Qwen3.5 module binds Q8_0 |
| Qwen4 in MLX or safetensors | | Its module reads experts from the SSD while it generates, in the layout of its GGUF. It needs a design of its own |

The downloads are those of the most used repository of Qwen3.5-9B in the format on Hugging Face, on 1 January 2027. The original has 2,741 K, and the MLX conversions of LM Studio 439 K with 4 bits and 352 K with 8.

## How it works

[`Checkpoint`](src/layout.rs) is read like the GGUF that the engine expects. Its header exists in memory, and the bytes of a tensor are made when they are read, 16 MB at a time on all processor cores. So the module, its checks and the layout of the weights on the GPU are the same as for a GGUF.

| Part | What it does |
| --- | --- |
| [`safetensors`](src/safetensors.rs) | Reads the directory of one file or of several with an index |
| [`qwen35`](src/qwen35.rs) | Checks the configuration, and says which tensor becomes which, in what order |
| [`values`](src/values.rs) | Decodes the numbers of each format and quantizes them as ggml does |
| [`tokenizer`](src/tokenizer.rs) | Writes the tokenizer as the metadata of a GGUF |
| [`position`](src/position.rs) | Reads at an offset of a shared file on each system |
| [`layout`](src/layout.rs) | Holds the header, makes the bytes and gives the fingerprint |
