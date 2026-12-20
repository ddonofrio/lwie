# Model profiles

A profile selects the model's conversation format and generation settings. The [module](../modules/README.md) owns the device optimizations. See [profile development](DEVELOPMENT.md) for adding another artifact.

| Profile | Publication | Default | Evidence |
| --- | --- | --- | --- |
| [omnicoder-9b](omnicoder-9b.json) | [Tesslate OmniCoder-9B](https://huggingface.co/Tesslate/OmniCoder-9B#recommended-sampling-parameters) | Reasoning, temperature 0.6, top-k 20, top-p 0.95 | [Q8_0](https://huggingface.co/Tesslate/OmniCoder-9B-GGUF/tree/c06117a99179f36962d782946970726b9fc9e533) loaded on Apple M5 Pro |
| [qwen3.5-9b](qwen3.5-9b.json) | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices) | General reasoning, temperature 1, top-k 20, top-p 0.95, presence penalty 1.5 | Profile and fixture checks. Hardware validation pending |

Each profile identifies a specific GGUF directory including tokenizer and template metadata. Renaming that file preserves the match. A new quantization, tokenizer or export can require a new profile. Header matching identifies the layout. Use a separate whole-file checksum for weight integrity.

The [SDK](../sdk/README.md) includes both profiles and reads extra JSON files from `LWIE_PROFILE_DIR` on discovery. Open the JSON to see every initial value including the seed and output budget. Application overrides can change generation settings per request.
