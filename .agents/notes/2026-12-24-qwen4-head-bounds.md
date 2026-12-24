# Bound the rows of the Qwen4 head offline

[Issue #51](https://github.com/ddonofrio/lwie/issues/51) asks whether the 20 best tokens can be selected exactly without scoring the whole Q6_K head. This change holds the part that needs neither the real head nor the Mac mini: [how Splash selects and what an exact selection keeps](../../modules/apple-m5-pro/qwen4/head.md), [the bounds](../../modules/apple-m5-pro/qwen4/compute/src/head.rs) and [the program that counts bytes](../../modules/apple-m5-pro/qwen4/compute/examples/head_bounds.rs). [QWEN4-17](../investigations/qwen4-17.md) stays open.

## Decisions

- The issue asked for two bounds, from the high bits and from the scales alone. The program also tries stored norms, one to five high bits, stored products with fixed directions, and chains of schemes. A weak result of the first two would otherwise leave open whether a better bound exists.
- The count is for a pass of 1, 4, 8 or 16 rows, because the rows of a decode step share one read of the head.
- The tool scores with the reference's own sum of products, so its selection can be compared bit for bit with the recorded `top20.tsv`.
- The Q6_K decoder gives its codes through a function that the bounds share. Its fixtures from llama.cpp pass unchanged.

## Validation

[The tests](../../modules/apple-m5-pro/qwen4/compute/tests/head.rs) check every bound against the f32 and the f64 score of each row, and the selection against a full sort, with repeated rows that tie. Two more tests give the bounds the inputs that reach them, so a bound that is slightly too small or needlessly loose fails. Eight deliberate errors were tried in the code. The first tests missed five. New tests now catch four of those. The fifth is the rounding margin of the planes, which rests on the derivation beside the constant. The same margin of the scales has a test, from an idea of the peer review.

CI's first run failed: its Clippy 1.100 refuses `chunks_exact` with a constant size, and the local 1.97 accepted it. The code now uses `as_chunks` there and passes both versions.

The program also ran on a synthetic head of the real size. It took 85 seconds to prepare 12 schemes and 37 seconds for 32 tokens on four cores, and no scheme lost a token. The counts of that run describe random weights, so they are not reported.

## Open work

The counts on the real head need the first file of the model and a record of the [scalar reference](2026-12-24-qwen4-reference.md) with at least two sequences.
