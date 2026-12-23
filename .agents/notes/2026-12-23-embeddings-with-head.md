# Serve embeddings beside a prediction head

`main` now loads the [prediction head](2026-12-23-serve-mtp.md) by default, so the resident model that serves embeddings usually has one. This merge settles how the two share a session.

- The head takes no part in an embedding. [`embed`](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) runs the prompt as generation does. The next generation resets the model, and `follow` empties the head's cache before it drafts.
- Embeddings and generation set the same session controls through one function. The attention reader is set after the reset, because a session with a head accepts another reader only at its first position.
- The `bench-mtp` build no longer refuses embeddings with a head.
- [Short prompts](2026-12-23-short-prompts.md) keep their exact passes with a head loaded, because the served path feeds the head only after the prompt.

A new [device check](../../modules/apple-m5-pro/qwen3.5/compute/src/hidden_check.rs) alternates drafted generations and embeddings at 15 prompt lengths against plain steps. It is type-checked and has not run on the device. The version becomes 0.4.0-alpha.
