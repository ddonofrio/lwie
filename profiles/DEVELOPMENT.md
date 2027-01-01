# Adding a model profile

1. Obtain the publisher's documented template, reasoning mode, sampling parameters and stop conditions. Record the source and artifact identity. Start with [the OmniCoder example](omnicoder-9b.json).
2. Inspect the module's validated GGUF header. Record SHA-256 over bytes from offset zero up to the start of tensor data, including alignment padding. For a folder of safetensors, add what [this command prints](../modules/checkpoint/DEVELOPMENT.md#add-a-published-model) to `checkpoints`. Match exactly one profile for each architecture and header fingerprint.
3. Check every field against the selected template and module. In the first Qwen3.5 module the tokenizer EOS and conversation delimiters determine stopping. Use the profile's `max_tokens` as the additional generation limit.
4. Test renamed files, incompatible layouts, ambiguous profiles, sampled defaults and deterministic output. Prove the [default performance rule](../modules/DEVELOPMENT.md) separately on each supported combination. Record validation status in the [index](README.md).
