# FORMAT-01 · Load other model formats without a file of our own

**Status.** Open · **Stage.** Implementation · **Scope.** Qwen3.5-9B from safetensors and MLX, Apple M5 Pro · **Opened.** 2027-01-01

## Reason

The maintainer asked that the engine load MLX models and other popular formats directly, besides GGUF. The question is which of them LWIE can compute with, and which change the weights.

## Explanation

The Qwen3.5 module computes with Q8_0 matrices: 32 signed codes and one FP16 scale for a block.

- **Original weights.** The Q8_0 GGUF is made from them by a fixed rule. The engine can apply that rule at load and get the same bytes.
- **MLX, affine.** A weight is `scale × code + bias` in groups of 64. MLX chooses the bias as a whole multiple `q` of the scale, so a weight is nearly `scale × (code + q)`. With 8 bits `code + q` needs up to nine bits and does not fit Q8_0. With 6 bits or fewer it fits, but MLX stores the scale and the bias in BF16, each rounded, and the shift that remains is as large as the rounding of Q8_0 and has one sign for a whole group. So neither form is exact. The plain way, decoding and quantizing again, has the smaller risk and one rule for every width.
- **Qwen4.** Its module reads experts from the SSD in the layout of its GGUF while it generates. A conversion at load does not serve it.

**Prediction.** A loaded folder with original weights gives the replies of its GGUF token by token, at the same speed. A different token refutes it.

## Evidence

- Code: [crate](../../modules/checkpoint/README.md), [tests](../../modules/checkpoint/tests/folder.rs), [comparison with a published GGUF](../../modules/checkpoint/tests/published.rs)
- Rule of the converter: `conversion/qwen.py`, `gguf-py/gguf/quants.py` of llama.cpp. Rule of MLX: `mlx/backend/cpu/quantized.cpp` and `mlx_vlm/models/qwen3_5`. Read on 2027-01-01 at their main branches
- Files: Tesslate/OmniCoder-9B `9edd36a3` beside its GGUF `c06117a9`, mlx-community/Qwen3.5-9B-MLX-4bit `938d8919` and 8bit `84f7c2de` beside unsloth/Qwen3.5-9B-GGUF `3885219b`

| Folder | Beside | Result |
| --- | --- | --- |
| OmniCoder-9B, BF16 | Its Q8_0 GGUF | All 427 tensors equal, except two numbers of `ssm_a` that differ in the last bit |
| Qwen3.5-9B, MLX 8 bits | Unsloth's Q8_0 | The farthest tensor is at a relative RMS distance of 1.3% |
| Qwen3.5-9B, MLX 4 bits | Unsloth's Q8_0 | The farthest tensor is at 11.5% |

Distance to the original weights, relative RMS over the first 512 rows:

| Matrix | Q8_0 | MLX 8 | MLX 8 as Q8_0 | MLX 4 | MLX 4 as Q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `embed_tokens` | 0.701% | 0.927% | 1.158% | 11.013% | 11.033% |
| `layers.0.mlp.up_proj` | 0.541% | 0.677% | 0.862% | 9.178% | 9.200% |
| `layers.7.self_attn.q_proj` | 0.543% | 0.708% | 0.888% | 9.218% | 9.239% |
| `layers.16.mlp.down_proj` | 0.555% | 0.708% | 0.896% | 9.393% | 9.416% |
| `layers.20.linear_attn.in_proj_qkv` | 0.551% | 0.709% | 0.894% | 9.333% | 9.354% |
| `layers.31.mlp.gate_proj` | 0.556% | 0.734% | 0.917% | 9.383% | 9.405% |

Missing: every run on the device, the load time and the memory there.

## History

- 2027-01-01 · Opened with the implementation. The comparison of the files ran on Linux.

## Next step

[The check on the Mac](../../modules/checkpoint/DEVELOPMENT.md#check-on-the-mac). Later candidates, each on its own: the prediction head inside Qwen's folder, GGUF files of other types, AWQ and GPTQ, FP8, and Qwen4. Reopen the exact mapping of MLX if a matrix form with a bias is ever added to the engine.
