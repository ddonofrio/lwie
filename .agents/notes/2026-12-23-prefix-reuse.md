# Resume a prompt after the prefix it shares with the previous one

Issue [#30](https://github.com/ddonofrio/lwie/issues/30) asked the Qwen3.5 module to stop processing a whole conversation on every request. The module now copies the recurrent states at up to three points of a prompt and starts the next request from the last copy inside the shared IDs. The [plugin guide](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#shared-prompt-prefixes) describes the behavior, and [PREFIX-01](../investigations/prefix-01.md) holds the hypothesis record.

Decisions:

- **Equal bits over longest reuse.** A resumed prompt keeps the block schedule of the whole prompt. Copies sit at full-block ends, and generated tokens are processed again when a later prompt repeats them.
- **Three copies by default.** The template marks the end of the last user query and of the system block. A new query changes the prompt right after the previous one, because the template drops earlier reasoning. Each copy takes about 53 MB, allocated on first use and skipped when the working set lacks room. Dropped copies leave their memory to the next prompt. The maintainer's rule keeps a measured improvement on by default.
- **Measurements process whole prompts.** The benchmark adapter and the two-visit example set `prefix_snapshots` to 0.

The daemon reports reused tokens as `cached_tokens` in both usage formats. The compute library also resumes prompts before generation with the prediction head. The plugin does not use that entry yet: serving the head is issue [#27](https://github.com/ddonofrio/lwie/issues/27).

Validation on Linux: `./scripts/check`, the compute library's unit tests that build there, and type checks with Clippy for `aarch64-apple-darwin`. The trace tests run in the macOS job. No Metal code ran. The device checks, the time to first token and the memory are pending on the M5 Pro, and the change waits for them. The version moves to `0.3.0-alpha`.
