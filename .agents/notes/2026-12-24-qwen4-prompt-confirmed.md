# Confirm the Qwen4 prompt record against the running Splash

The [reference prompts](../../modules/apple-m5-pro/qwen4/fixtures/prompts.json) of [pull request #56](https://github.com/ddonofrio/lwie/pull/56) came from Splash's request preparation run offline. On 24 December 2026 the [device check](../../modules/apple-m5-pro/qwen4/prompt.md#device-check) compared them with Splash 1.9.1 on the Mac, loaded with the launch's own settings. All 21 cases agree.

One case, the quoted control token, is compared by text and count only, because the server's tokenizer endpoint reads the quoted text as the token. Its IDs rest on the offline run.

[QWEN4-13](../investigations/qwen4-13.md) is now Confirmed, so the [Qwen4 module](../../modules/apple-m5-pro/qwen4/README.md) can use these prompts as its reference. The branch also joined the module base from `main`, and its README links the prompt record.
