# Qwen4-35B-A3B on Apple M5 Pro

See the [development guide](DEVELOPMENT.md) for tests and open checks. [Issue #41](https://github.com/ddonofrio/lwie/issues/41) holds the goal, the verified facts and the order of the work.

This module is in [beta](../../../DEVELOPMENT.md#version-stages), like the rest of LWIE. The SDK and the HTTP server generate text with it, and a follow-up turn [reads only what is new](prefix-reuse.md). It checks every tensor of the file and reports a mismatch by name, and it reports its [memory plan](compute/README.md#memory-plan). The supported file is Unsloth's `UD-IQ4_XS` export in two GGUF parts, 912 tensors in total.

- **[Get and use the model](guide.md)** · Files, build, first reply, memory, limits and known issues
- [Compute library](compute/README.md) · Reader, binder, memory plan, device layer, scalar decoders and the [scalar reference](compute/REFERENCE.md) of the trunk and the prediction block
- [The plain step](plain-step.md) · How one token goes through the whole model
- [The verify pass](verify-pass.md) · How a pass checks a tree of guesses and commits the ones that stay
- [The prompt pass](prompt-pass.md) · How many tokens of a prompt go through the model at once, and [its times](../../../benchmarks/results/qwen4-prompt/README.md)
- [Reusing the start of a prompt](prefix-reuse.md) · What a follow-up turn does not read again, and what that keeps in memory, with [its times](../../../benchmarks/results/qwen4-prefix-reuse/README.md)
- [Attention](attention.md) · How keys and values are stored, and the kernels of the ten attention blocks, with their times
- [The recurrent step](recurrent-step.md) · How the rows of a tree share one read of the recurrent state
- [Expert routing](routing.md) · How widely the experts are used, and what a store with fewer slots than experts reads
- [The expert store](expert-store.md) · How the engine holds the experts in memory and reads a missing one
- [Reading experts ahead](read-ahead.md) · How the engine guesses the next missing experts at the start of a reply. Off until that form is timed
- [The speculation loop](speculation.md) · Which guesses the target checks and why the text stays exact
- [Which guesses are worth their time](guessing.md) · Rows, drafts, copied and leftover guesses, scored on recorded replies with modeled times
- [What a verify row costs by its place](row-price.md) · New experts of a second child and of a deeper row, and what two prices gain
- [The dense products](dense-products.md) · The matrices of a pass, the kernels that multiply them and the mixes of the streams
- [Dispatches and the GPU's cores](grids.md) · The threadgroups of every dispatch, and those that end on few cores
- [The draft](draft.md) · The DFlash2 kernels that guess seven tokens in one run
- [The n-gram embedding](ngram.md) · Its rows on the SSD, their cache and the kernels
- [The output head](head.md) · How Splash selects the best tokens, the head and the sampler of the engine, and the bounds under study
- [Splash decode profile](splash-profile.md) · Where the reference engine spends a cycle on this Mac, and what is left to gain
- [LWIE's cycle profile](cycle-profile.md) · The same for this engine, stage by stage beside Splash
- [Where one more GB goes](memory-budget.md) · What a larger expert store, read-ahead and other uses of memory gain
- [Native module](plugin/README.md) · Entry point for the SDK
- [The prompt Splash feeds the model](prompt.md) · Template, reasoning, stop tokens and tokenizer, with [reference prompts](fixtures/prompts.json)
- [The fastest way to run a routed expert](expert-pass.md) · Layouts, kernels, their times and what they cost to prepare
- [The ends of heavy dispatches](tails.md) · Every wait of a block, and which dispatch gains from starting inside it
- [The prediction block against DFlash2](prediction-block.md) · What a guess of each draft costs and how many guesses are kept
