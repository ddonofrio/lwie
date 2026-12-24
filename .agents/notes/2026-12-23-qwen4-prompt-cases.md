# Cover the Qwen4 prompt rules with reference cases

The peer review of [the Qwen4 prompt record](2026-12-23-qwen4-prompt.md) in [pull request #56](https://github.com/ddonofrio/lwie/pull/56) found rules without a reference case. Ten were added to the [reference prompts](../../modules/apple-m5-pro/qwen4/fixtures/prompts.json), for 21 in total. They cover efforts, joined leading instructions, a later developer message, tools without `type`, argument types, malformed arguments, unknown call IDs and `preserve_thinking: false`.

The headers of the Qwen3.5 and Qwen4 GGUFs were compared on the Mac by reading only. Tokens and merges are equal and six token types differ. The [tokenizer section](../../modules/apple-m5-pro/qwen4/prompt.md#tokenizer) records it, so the Qwen4 module can share the tests of the vocabulary tables.

Validation: the new cases come from the same offline run of Splash's request preparation. [QWEN4-13](../investigations/qwen4-13.md) stays open until the check against Splash on the Mac, and names the one case whose IDs the server cannot confirm.
