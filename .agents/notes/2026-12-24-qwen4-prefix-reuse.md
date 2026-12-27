# Reuse the start of a Qwen4 prompt

[Issue #94](https://github.com/ddonofrio/lwie/issues/94) lets a prompt start after the part that it shares with the text before. This change holds [the plan](../../modules/apple-m5-pro/qwen4/compute/src/prefix.rs), the copies of the recurrent state, [the conversation](../../modules/apple-m5-pro/qwen4/compute/src/speculation/conversation.rs) that keeps a session between requests, and the setting `prefix_snapshots`. [The guide](../../modules/apple-m5-pro/qwen4/prefix-reuse.md) states the rules. It also connects [the prompt pass](../../modules/apple-m5-pro/qwen4/prompt-pass.md) and the full context to the module.

## Choices

- **A copy stands at a multiple of 64 tokens.** The issue moves it back to the end of a full chunk, as Qwen3.5 does. Here the bits of a row do not depend on the chunk, so the copy can stand closer to the wanted place and fewer tokens are read again. The default form of the recurrent state sets its scales anew every 64 rows. A state that goes row by row would allow a multiple of four.
- **Generated state serves a prompt without a seed.** The issue excludes it. Such a request makes no promise about its bits, and the next turn then reads only what is new. A request with a seed never starts from it.
- **The draft has to agree too.** Its window decides the guesses, and the guesses decide which draws a reply uses. So a request with a seed compares the window with the one that its prompt would leave.
- **The draft's window forgets eight tokens more than it holds places for.** In the matrix units the block writes its own eight rows over the oldest places, so a text that goes back does not find those tokens again. `held` starts after them, and the kernel sees no place outside `held`.
- **A chunk with copies runs the recurrent step once for each part.** Each part takes its first three taps from the raw rows of the copy before it. So no kernel knows of copies, and a prompt that starts between two blocks of 16 rows can still make them at any place that `Options::copy_step` allows. Only a request with a seed needs equal bits, and it starts at a multiple of that step.
- **A request with a seed takes the form of its whole prompt.** `Options::few` gives a prompt pass of up to 511 tokens another first mix product. `Options::as_whole` fixes the choice by the tokens of the whole prompt, over the same compiled kernels, and `prefix::Held::few` says which form the reusable tokens have.
- **An error drops the session**, so a state in doubt never serves the next request.
- **The service announces what the loaded model holds.** A Qwen4 conversation ends 16 tokens before the `context` setting, because the rows of a pass need places. `GET /v1/models` gave the setting, so a client could plan for tokens that the engine refuses. It takes the context from the device now, and the setting when a module gives none.

## Validation

[The tests of the plan](../../modules/apple-m5-pro/qwen4/compute/src/prefix.rs), of the memory account, of the positions that the template gives and of the setting ran on Linux. [The device tests](../../modules/apple-m5-pro/qwen4/compute/tests/prefix.rs) ran on Linux in the emulator of [the prompt pass](2026-12-24-qwen4-prompt-pass.md), on a small made model.

On the Mac mini the device tests, the bits of resumed prompts on the real model and the check of seeds pass. [The report](../../benchmarks/results/qwen4-prefix-reuse/README.md) has the times, and [QWEN4-46](../investigations/qwen4-46.md) the decision.
