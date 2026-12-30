# Apply the review of the README

## Problem

An independent reader reviewed the [README](../../README.md). The text under the charts of Qwen3.5 did not say that the lead is smaller on prose and conversation. The first-token caption beside Splash held for prompts of about 40 tokens only, and said so nowhere. The lead of 152.2% compares adaptive drafts with four fixed ones. The lines of conditions left out the sampling and the drafts, and the project had three spellings.

## Change

- The [program of the Qwen3.5 section](../../benchmarks/results/omnicoder-m5-pro-v5/protocol/publish.py) writes the lead on code, conversation and prose at 10K tokens, the lead with four drafts in both engines, and temperature 0.
- The conditions beside Splash say that replies which rewrite a text have about 430 to 1,024 tokens.
- The captions beside Splash give the prompt length of the first token, its lead after long prompts, and the range over the four prompts. "New code" is now "the Go function". The conditions name the sampling and that each engine has its own DFlash draft.
- The name is LWIE everywhere in the README. "Louie" stays as the pronunciation.

## Validation

Each figure was read in the closed reports of [Qwen3.5](../../benchmarks/results/omnicoder-m5-pro-v5/report.md) and [Qwen4](../../benchmarks/results/qwen4-beside-splash-v2/report.md). The prompts of the first-token chart have 38 to 49 tokens. The study's tests and `scripts/check_docs.py` passed. Nothing was measured.

## Open

The Splash charts still say "New code" and "sampling of Splash's launch" until they are drawn again from the run folder on the Mac.
