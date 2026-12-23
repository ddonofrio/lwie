# QWEN4-13 · The exact prompt of the Splash launch

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 as launched on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

Issue [#45](https://github.com/ddonofrio/lwie/issues/45), part of [#41](https://github.com/ddonofrio/lwie/issues/41). LWIE is compared with Splash in speed and fidelity. A prompt that differs by one token compares them on different inputs.

## Explanation

The question is which token sequence the launch feeds the model for a chat request and which rules produce it. Splash renders the GGUF's own template unchanged and tokenizes the template's and the caller's text in one run between control tokens. The [prompt note](../../modules/apple-m5-pro/qwen4/prompt.md) holds the rules with their sources.

## Evidence

- [Prompt note](../../modules/apple-m5-pro/qwen4/prompt.md) and 21 [reference prompts](../../modules/apple-m5-pro/qwen4/fixtures/prompts.json) with text and token IDs
- The IDs come from Splash's request preparation, commit `4250b866`, run on Linux without an engine over the tokenizer Splash derived from the launch's GGUF. `tokenizer.json` has SHA-256 `aaa11f4df413fe6adfc94feb135ba1cfecf0f9df04183057d1f2ef5096c32304`.
- Agreement with the launch's log of 2026-12-22: the same template line, and 49 input tokens for the `code` prompt.
- The Qwen3.5 and Qwen4 GGUF headers hold equal tokens and merges. Six token types differ.
- **Missing.** The comparison with the running server on the Mac. It can confirm the IDs of every case but the quoted control token, whose IDs rest on the offline preparation alone.

## History

- 2026-12-23 · Opened from issue #45. Rules read, reference prompts produced offline.
- 2026-12-23 · Ten reference prompts added after the [peer review](https://github.com/ddonofrio/lwie/pull/56), for rules that had no case. The two GGUF headers were compared on the Mac by reading only.

## Next step

Run the [device check](../../modules/apple-m5-pro/qwen4/prompt.md#device-check) when the Mac is free. Confirm if every case agrees. Reopen if the launch changes its Splash version, GGUF or template.
