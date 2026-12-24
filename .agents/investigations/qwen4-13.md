# QWEN4-13 · The exact prompt of the Splash launch

**Status.** Confirmed · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 as launched on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

Issue [#45](https://github.com/ddonofrio/lwie/issues/45), part of [#41](https://github.com/ddonofrio/lwie/issues/41). LWIE is compared with Splash in speed and fidelity. A prompt that differs by one token compares them on different inputs.

## Explanation

The question is which token sequence the launch feeds the model for a chat request and which rules produce it. Splash renders the GGUF's own template unchanged and tokenizes the template's and the caller's text in one run between control tokens. The [prompt note](../../modules/apple-m5-pro/qwen4/prompt.md) holds the rules with their sources.

## Evidence

- [Prompt note](../../modules/apple-m5-pro/qwen4/prompt.md) and 21 [reference prompts](../../modules/apple-m5-pro/qwen4/fixtures/prompts.json) with text and token IDs
- The IDs come from Splash's request preparation, commit `4250b866`, run on Linux without an engine over the tokenizer Splash derived from the launch's GGUF. `tokenizer.json` has SHA-256 `aaa11f4df413fe6adfc94feb135ba1cfecf0f9df04183057d1f2ef5096c32304`.
- Agreement with the launch's log of 2026-12-22: the same template line, and 49 input tokens for the `code` prompt.
- The Qwen3.5 and Qwen4 GGUF headers hold equal tokens and merges. Six token types differ.
- Device check of 2026-12-24 on the Mac: [`check_splash.py`](../../modules/apple-m5-pro/qwen4/fixtures/check_splash.py) at `b3eb28d` against Splash 1.9.1 loaded with the launch's `serve.sh`. All 21 cases agree, exit code 0. Its full output stays on the Mac.
- **Missing.** Server confirmation of the IDs of the quoted control token. The server confirms its text and its count of 33. Reading the quoted text as control tokens would give a lower count, so that error is ruled out. The exact IDs rest on the offline preparation alone.

## History

- 2026-12-23 · Opened from issue #45. Rules read, reference prompts produced offline.
- 2026-12-23 · Ten reference prompts added after the [peer review](https://github.com/ddonofrio/lwie/pull/56), for rules that had no case. The two GGUF headers were compared on the Mac by reading only.
- 2026-12-24 · Confirmed. The running Splash agreed on every case, during the baseline work of [issue #42](https://github.com/ddonofrio/lwie/issues/42).

## Next step

None. Reopen and repeat the [device check](../../modules/apple-m5-pro/qwen4/prompt.md#device-check) if the launch changes its Splash version, GGUF or template.
