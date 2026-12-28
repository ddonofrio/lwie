# Qwen4 compute library

See [development](DEVELOPMENT.md) for the checks. This private Rust package holds the parts of the Qwen4 module that need no device, and the base of its execution on Apple silicon.

## On every machine

- [The reader](src/gguf.rs) opens both files of the model from the path of the first. It bounds the metadata and every tensor span.
- [The binder](src/qwen4.rs) matches the metadata and each tensor with the supported file. It returns the trunk and the prediction block as separate groups.
- [The decoders](src/decode.rs) turn stored blocks into f32. They are the scalar reference for device kernels.
- [The reference](REFERENCE.md) runs the trunk and the prediction block in f32 on the CPU and records their logits, routing and hidden rows. It is for comparisons, not for serving.
- [The expert layouts](src/expert.rs) and [the expert pass](src/expert_pass.metal) are the candidates of [a measurement](../expert-pass.md). No engine uses them yet.
- [The routing tools](src/routing/mod.rs) measure how concentrated the recorded expert routes are and [replay them](src/routing/store.rs) against a store with fewer slots than experts. The [routing note](../routing.md) explains the report.
- [The memory plan](src/memory.rs) divides the [memory ceiling](#memory-plan) among the parts of the engine.
- [The placement of the dense weights](src/dense.rs) and [the reads of the files](src/files.rs) decide what goes to device memory, and bring it there.
- [The comparison](src/check.rs) gives the error of a kernel against the scalar result, for the [stage check](DEVELOPMENT.md#check-a-kernel-on-the-real-model).
- [The tokenizer](src/tokenizer/mod.rs) reads the vocabulary and the merges from the first file, and turns text into tokens by [the rules of Splash](../prompt.md#tokenizer). Its tables hold 11.0 MB.
- [The speculation loop](src/speculation.rs) chooses the guesses that a pass checks and tests them. The [note](../speculation.md) states its rules.
- [The expert store](src/expert_store/mod.rs) keeps the account of the resident experts and reads the missing ones. Its device part needs Apple silicon. [Its guide](../expert-store.md) explains both.
- [The n-gram rows](src/ngram/store.rs) come from the second file through a cache, and [their history](src/ngram/history.rs) places the rows that the convolution reads. The [n-gram note](../ngram.md) explains both.
- [The draft's folder and weights](src/draft/mod.rs) read a DFlash2 draft and round its matrices to 4 bits. The [draft note](../draft.md) explains it.
- [The expert step](src/expert_step/device.rs) routes the rows of a block on the device and runs their experts, with [a wait](../expert-store.md#the-expert-step) for those that are not in memory.
- [The head bounds](src/head.rs) are an offline study of [the output head](../head.md): which rows can be among the 20 best tokens.
- [The sampler](src/output/sampler.rs) draws a token from the best scores of a row, and [the scalar selection](src/output.rs) finds them in the scores of the whole vocabulary.

## On Apple silicon

- [The device layer](src/metal/mod.rs) owns the device, its buffers, the compiled kernels and the commands. [The bridge](src/metal/bridge.m) holds its Metal calls.
- [The model](src/model.rs) loads the dense weights and keeps them with their plan.
- [The draft](src/draft/run.rs) guesses the next seven tokens and gives the odds of 16 candidates for each.
- [The engine](src/engine/device.rs) runs one token through every block and gives the best ones to follow. [The note](../plain-step.md) explains its chain.
- [The embedding](src/embedding.rs) is the first kernel: it copies the row of each token into the four streams.
- [The conversation](src/speculation/conversation.rs) keeps a session between prompts and starts the next one where [the plan](src/prefix.rs) says. [The note](../prefix-reuse.md) explains it.
- [The n-gram stage](src/ngram/kernels.rs) adds the gated n-gram rows and their convolution into the streams before block 1.
- [The dense products](src/dense_product.rs) multiply every other dense matrix by the rows of a pass, in [an order](src/dense_product/arrange.rs) of the same size as the file's. [The note](../dense-products.md) explains their use.
- [The stream mixes](src/stream_mix.rs) turn the four streams of a row into the one that a mixer, the experts or the head reads, in [two dispatches](../dense-products.md#the-mixes).
- [The recurrent step](src/recurrent.rs) plans the rows of a pass on every machine and runs them on the device. [Its note](../recurrent-step.md) explains it.
- [The attention](src/attention.rs) stores int8 keys and values and attends to them, for the rows of a tree. [Its note](../attention.md) holds the layout.
- [The head](src/output/head.rs) scores the vocabulary for the final rows and [selects](src/output/select.metal) the best tokens of each. [The note](../head.md#the-head-of-the-engine) explains it.

## Memory plan

The plan is a pure function of the ceiling, the reserve for an image model, the context and the size of each part. Experts take what the other parts leave. Keys and values grow by extents of 4,096 tokens, 45,219,840 bytes each, and every extent comes out of the expert store. [The engine](src/engine/room.rs) counts the extents of its texts before each pass. The store gives back whole chunks of 32 slots first, and takes them again once a text is gone.

| Part | Bytes | Source |
| --- | ---: | --- |
| Dense weights, in the formats of the file | 2,463,085,056 | The shapes that the binder checks, plus less than 1 MB of alignment |
| Draft | 406,208,512 | What Splash plans for its own. A load of the module takes the size of the folder it finds instead, 435,828,480 bytes for five layers, or none |
| Recurrent state, histories, captured rows and the rows between dispatches | 125,091,616 | [The engine](src/engine/mod.rs), compared with its buffers by a test |
| N-gram row cache | 33,554,432 | The smallest size that found as many rows as Splash's 208,683,008 bytes on replies, in [QWEN4-37](../../../../.agents/investigations/qwen4-37.md) |
| Scores, norms and selection of the output head, for 16 rows | 20,503,360 | The buffers of [the head](../head.md#skipping-tokens) |
| Scores and lists of the blocks that attention chooses in a long context | 3,350,528 | The buffers for the 16 rows of a pass, with those of the near scores. A prompt takes room for more rows from the expert store while it runs |
| Host process, pipelines, command memory, tokenizer, and experts and rows on their way from the SSD | 100,000,000 | [QWEN4-30](../../../../.agents/investigations/qwen4-30.md) measured 86 MB with the engine's store and its staging memory. The tokenizer adds 11 MB. The pipelines of the other stages are not measured yet |
| Room of the image model, left empty | 901,939,200 | [The decision](https://github.com/ddonofrio/lwie/issues/78) |

Under the ceiling of 20,030,000,000 bytes this leaves room for 9,376 expert slots at an empty context and 8,526 at 131,072 tokens. [The module](../plugin/README.md) has a ceiling of 19,800,000,000 bytes and other settings, and ran with 8,764 slots on short prompts and 8,672 at 129,242 tokens. Stores with the same bytes held on the Mac mini for ten minutes with swap level. The store has to be filled by the device: when the processor wrote it, the system compressed what the device had not used yet, and swap grew. The store never has fewer than 256 slots, the experts of one block, because a prompt goes through all of them.

**What the module changes.** Two settings of `Limits` keep [tables with a row for each token](src/token_rows.rs) in their files, and the rows used last in memory. `stream_embedding` takes 337,562,624 bytes off the dense weights and `stream_draft` 236,345,344 off the draft. Its ceiling is 19,800,000,000 bytes, and `short_saving` leaves 1,311,375,360 of them unused up to 12,288 tokens. Those are the keys and values of a full context past that length, and they take these bytes first, so the store keeps one size and the process grows as Splash's does. Together the settings keep the process [below Splash's](../../../../benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length), with 8,699 slots at 4,805 tokens and 8,672 from 31,000 to 110,000 beside [one copy of a prompt's state](../prefix-reuse.md). `Limits::default()` has none of these settings. The examples `plain_step`, `speculate`, `verify_pass`, `long_context` and `hold_memory` start from it, so without options of their own they hold about 610 expert slots more than the module on short contexts and 150 fewer on a full one.

The copies of [a reused prompt](../prefix-reuse.md#memory) take 66 MB each from the same room, when a prompt first needs one.

## Two files

The first file ends its name with `-00001-of-00002.gguf`, and the second ends it with `-00002-of-00002.gguf` in the same folder. The rest of the name is free. A symbolic link to the first file also works, with the second beside the link or beside its target. Both files declare `split.no`, `split.count` and `split.tensors.count`, and the reader checks the three in each. The second file holds one tensor, the n-gram table.

## What the binder accepts

The tables in [the binder](src/qwen4.rs) are the specification. Blocks 0 to 39 are the trunk, with full attention in every fourth block and recurrent mixers in the others. Block 40 is the model's own prediction block. The supported file includes it, and the binder requires it.

The error names the first missing, extra or different tensor or key with the value expected. The arrays of the n-gram hash and the per-layer lists are checked for length and kept as they are.

## Block formats

| Format | Values per block | Bytes per block | Block, in stored order |
| --- | ---: | ---: | --- |
| F32 | 1 | 4 | the value |
| F16 | 1 | 2 | the value |
| BF16 | 1 | 2 | the value |
| Q8_0 | 32 | 34 | scale, 32 codes |
| IQ4_NL | 32 | 18 | scale, 16 bytes of 4-bit codes |
| IQ4_XS | 256 | 136 | scale, 2 + 4 bytes of 6-bit multipliers, 128 bytes of codes |
| Q4_K | 256 | 144 | scale, minimum, 12 bytes of 6-bit multipliers, 128 bytes of codes |
| Q5_K | 256 | 176 | as Q4_K, with 32 bytes of fifth bits before the codes |
| Q6_K | 256 | 210 | 128 bytes of low bits, 64 of high bits, 16 multipliers, scale |

Scales and minimums are F16. [The reference and its license](THIRD_PARTY_NOTICES.md) come from llama.cpp.
