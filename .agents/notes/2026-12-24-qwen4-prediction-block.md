# Add the prediction block and the routing guess to the Qwen4 reference

The runs of the scalar reference on the real file are slow, and three tickets read them. This change adds what [issue #49](https://github.com/ddonofrio/lwie/issues/49) and [issue #50](https://github.com/ddonofrio/lwie/issues/50) need, so that one run on the Mac mini records everything. It follows [the reference of the trunk](2026-12-24-qwen4-reference.md).

## What it adds

- [The model's own prediction block](../../modules/apple-m5-pro/qwen4/compute/src/reference/draft.rs), with drafts of any depth from every prefix of a text. [The guide](../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md#the-prediction-block) cites each formula.
- The experts that the next block's router picks for the row that a block's experts read. Splash reads experts ahead with that guess.
- [A compact record](../../modules/apple-m5-pro/qwen4/compute/src/reference/record.rs), without the logits, the residual rows and the captured blocks. The logits of a session of 8,000 tokens would take 8 GB.

## Decisions

- A draft reads the tokens of the text and not its own guesses. A guess only counts while every guess before it equals the text, so the greedy figures over greedy text do not change. For text sampled from the target, the same rows give the chance that each guess was kept.
- A drafted row attends to the rows of its prefix, which read the trunk's streams, and to the rows of its own draft. The attention of the trunk and of the drafts is the same code. The trunk's differences from llama.cpp stayed as they were.

## Validation

[The generator](../../modules/apple-m5-pro/qwen4/compute/tests/fixtures/reference/generate.cpp) now gives the tiny model a prediction block and drives it as llama.cpp's own `draft-mtp` does. It runs the text, removes the rows after each start and drafts six steps. The files of the trunk came out byte for byte as before.

| Comparison with llama.cpp `7b923e60` | Largest difference, over the root mean square | Limit in the test |
| --- | ---: | ---: |
| Streams and logits over the text | 6.0e-7 | 1e-4 |
| Final mix at depths 1 to 6, from 37 starts | 9.4e-7 | 1e-4 |

The chosen experts are equal in every step. llama.cpp has no value for the routing guess, so its test multiplies llama.cpp's rows by the next router.

The example also ran the sparse full-size model of zeros on Linux: 40 tokens with drafts of 7 steps took 20 seconds on four cores, and every file had its expected size. This says nothing about the values of the real file.

## Open work

The real file has not been run. [The protocol of issue #43](../../benchmarks/qwen4-fidelity.md) gives the texts and the comparison. Its acceptance by depth, its routes and its time belong to the turn on the Mac mini, with [QWEN4-14](../investigations/qwen4-14.md).

Splash does not agree with itself on more than 96.4% of first choices when it prefills the same text in another way, as [issue #43](https://github.com/ddonofrio/lwie/issues/43) found. So a result near that value does not show a wrong formula, and the captured blocks are the place to look for one.
