# Record the prompt Splash feeds Qwen4

[Issue #45](https://github.com/ddonofrio/lwie/issues/45) asked for the exact token sequence of the maintainer's Splash launch, so that LWIE's Qwen4 module is measured on the same input. The [prompt note](../../modules/apple-m5-pro/qwen4/prompt.md) gives the rules with file and line, and [reference prompts](../../modules/apple-m5-pro/qwen4/fixtures/prompts.json) give eleven requests with their text and token IDs. The investigation is [QWEN4-13](../investigations/qwen4-13.md).

The reading found that the Qwen3.5 module's way of encoding each prompt part alone gives other IDs than Splash, that Qwen4 takes whole vocabulary pieces before merges, and that Splash stops at two tokens where the Qwen3.5 module stops at five. The note lives in a new `qwen4` directory beside `qwen3.5`, where the module will be. The version moves to `0.2.3-alpha`.

Validation: the IDs come from Splash's own request preparation run on Linux without an engine, and agree with the launch's log on the one prompt it records. [The device check](../../modules/apple-m5-pro/qwen4/prompt.md#device-check) was exercised against that same preparation behind a local HTTP stub, where the eleven cases agree. Its run against Splash on the Mac is pending. No engine code changed.
