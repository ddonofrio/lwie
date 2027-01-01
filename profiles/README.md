# Model profiles

A profile selects the model's conversation format and generation settings. The [module](../modules/README.md) owns the device optimizations. See [profile development](DEVELOPMENT.md) for adding another artifact.

| Profile | Publication | Default | Evidence |
| --- | --- | --- | --- |
| [omnicoder-9b](omnicoder-9b.json) | [Tesslate OmniCoder-9B](https://huggingface.co/Tesslate/OmniCoder-9B#recommended-sampling-parameters) | Reasoning, temperature 0.6, top-k 20, top-p 0.95 | [Q8_0](https://huggingface.co/Tesslate/OmniCoder-9B-GGUF/tree/c06117a99179f36962d782946970726b9fc9e533) loaded on Apple M5 Pro |
| [qwen3.5-9b](qwen3.5-9b.json) | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices) | General reasoning, temperature 1, top-k 20, top-p 0.95, presence penalty 1.5 | Profile and fixture checks. Hardware validation pending |
| [qwen4-35b-a3b](qwen4-35b-a3b.json) | [The launch of issue #41](https://github.com/ddonofrio/lwie/issues/41) | Reasoning high, temperature 1, top-k 20, top-p 0.95, no penalties | UD-IQ4_XS [generated on Apple M5 Pro](../.agents/investigations/qwen4-45.md). [Its module](../modules/apple-m5-pro/qwen4/plugin/README.md) is in beta |

A profile matches two values, the model architecture and a SHA-256 fingerprint of the header region **inside the GGUF file**. The fingerprint covers every byte from the beginning of the file up to the first tensor data byte. This includes metadata, tokenizer and template information, the tensor directory and any alignment padding before the tensor data.

`checkpoints` lists [fingerprints of the same model in other formats](../modules/checkpoint/README.md#identity), which select the profile too.

The filename and parent folder are labels. Renaming or moving the file preserves the match. A new quantization, tokenizer or export can require a new profile. Use a separate whole-file checksum to verify the weights.

The [SDK](../sdk/README.md) includes these profiles and reads extra JSON files from `LWIE_PROFILE_DIR` on discovery. A copy of an included profile there counts as a second match, and the SDK then refuses the model. Open the JSON to see every initial value including the seed and output budget. A profile can leave the seed out, as Qwen4's does. A request then has a random seed unless the application sends one. Application overrides can change generation settings per request.
