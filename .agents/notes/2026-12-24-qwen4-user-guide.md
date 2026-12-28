# Tell a user how to get and start Qwen4

[Issue #137](https://github.com/ddonofrio/lwie/issues/137) asked what a person lacks to use Qwen4 by following the documents alone. The answer is [the guide](../../modules/apple-m5-pro/qwen4/guide.md). It lives in the module's folder, because [the module's rule](../../modules/apple-m5-pro/qwen4/DEVELOPMENT.md) keeps the module out of the installation guide until issue #95 passes. Settings stay in [the reference](../../modules/apple-m5-pro/qwen4/plugin/README.md), their one home.

## What the search found

- **The publisher replaced the first model file.** The Mac mini's file is the one of revision `93903a4` (2026-12-04), by the SHA-256 in the pointer file. Since 2026-12-07 `main` has another one of the same size, `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832`. The guide pins the first. Nobody has compared their headers or weights yet. The two pointers and the draft's were read through a web reader, because the cloud machine cannot reach Hugging Face.
- **Two drafts exist.** The one in [the Splash baseline](../../benchmarks/results/qwen4-splash-baseline/README.md), `50dd263e…` with 790,326,352 bytes, is RadixArk's. The guide names incoai's, the choice of [issue #89](https://github.com/ddonofrio/lwie/issues/89). Its sum comes from the publisher, and the copy that the Mac's tests read has the same one.
- **A profile folder with bundled profiles breaks them.** The SDK adds the files of `LWIE_PROFILE_DIR` to its own and refuses a model with two matches. The guide installs one file in a folder of its own. Loading the same profile twice gave that error on Linux.
- **A name found both parts of a model.** [The lookup](../../cli/src/lookup.rs) now offers the first part only. A path still reaches any file, and the module then says to open the first one.
- **The service announces 131,072 tokens while the engine holds 2,051.** The guide says to load with `-c 2051`. Issue #92 removes the limit.

## Validation

The lookup test fails without the change. [The guide](../../modules/apple-m5-pro/qwen4/guide.md#what-has-run) lists the commands that ran on Linux and those that need the Mac.
