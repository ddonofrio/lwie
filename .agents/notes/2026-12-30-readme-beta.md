# Bring the README up to date with the beta

## Problem

The [README](../../README.md) named only Qwen3.5 as a target and sent a reader to OmniCoder alone. It left out the terminal client, the Qwen4 guide and the declared output from its index. It said that embeddings are on by default for every model, and Qwen4 provides none. The Qwen4 guide listed guaranteed JSON, forced tool calls and the Anthropic format as missing, and the profile index said that the Qwen4 module was in development.

## Change

- The start section names macOS 27 and its SDK, the Anthropic format, the prediction head and the Qwen4 guide.
- The section on how a model runs names Qwen4 as the second target.
- The index has rows for the [terminal client](../../cli/README.md), the [Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) and [declared output](../../modules/grammar/README.md).
- The embeddings row names Qwen3.5.
- The [Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) describes the three features and says that the commit it pins is older than them.
- The [profile index](../../profiles/README.md) names the beta.

The structure, the charts and every performance figure stay as they were.

## Validation

`python3 -B scripts/check_docs.py` passed. Each statement was read in the guides and the source of `acb3164`. No command ran on a Mac.

## Open

When the guides pin the beta tag, remove the sentence of the Qwen4 guide about the older commit. The performance section changes when the final series has its closed report. The version rises when the change merges.
