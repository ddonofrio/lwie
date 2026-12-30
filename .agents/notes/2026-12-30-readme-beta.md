# Bring the README up to date with the beta, and build Qwen4 with the launcher

## Problem

The [README](../../README.md) named only Qwen3.5 as a target and sent a reader to OmniCoder alone. It left out the terminal client, the Qwen4 guide and the declared output from its index. It said that embeddings are on by default for every model, and Qwen4 provides none. The Qwen4 guide listed guaranteed JSON, forced tool calls and the Anthropic format as missing, and the profile index said that the Qwen4 module was in development.

## Change

- The [build script](../../scripts/build) builds the Qwen4 module, and the [launcher](../../lwie) runs it when either module is missing. An older checkout therefore builds it at its next start. Until now the module was left out on purpose, until its comparison with Splash passed.
- The start section names macOS 27 and its SDK, the Anthropic format, the prediction head and the Qwen4 guide.
- The section on how a model runs names Qwen4 as the second target.
- The index has rows for the [terminal client](../../cli/README.md), the [Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) and [declared output](../../modules/grammar/README.md).
- The embeddings row names Qwen3.5.
- The [Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) describes the three features.
- Both install guides pin `acb3164f`, 0.59.3-beta, which has the three features. Its code is that of `49b680a8`, the commit of the final series.
- The [profile index](../../profiles/README.md) names the beta.

The structure, the charts and every performance figure stay as they were.

## Validation

`python3 -B scripts/check_docs.py` passed. Each statement was read in the guides and the source of `acb3164`. On Linux a fresh clone at the pinned commit built with the launcher, and the Qwen4 module built by name. The launcher of this change built both modules in a fresh clone too. [The launcher's test](../../scripts/test_launcher.py) failed before the change and passes after it. No command ran on a Mac.

## Open

The guides pin the beta tag when it exists ([issue #334](https://github.com/ddonofrio/lwie/issues/334)). They have not run on the Mac at the new commit. The performance section changes when the final series has its closed report. **The launcher with Qwen4 has not run on the M5 Pro yet**, which waits for the final series.
