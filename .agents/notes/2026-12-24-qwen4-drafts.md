# Prepare the comparison of Qwen4's draft models

[Issue #50](https://github.com/ddonofrio/lwie/issues/50) asks whether the model's own prediction block drafts better than DFlash2. This change adds what does not need the Mac: the [protocol](../../benchmarks/qwen4-drafts.md), the [scoring tool](../../benchmarks/drafts.py), a [DFlash2 reference](../../benchmarks/dflash.py) and the [cost of a guess](../../modules/apple-m5-pro/qwen4/prediction-block.md). The investigation is [QWEN4-16](../investigations/qwen4-16.md).

## Decisions

- **Text instead of new samples.** On text the target sampled, the chance that a token was a kept guess follows from both odds. One record per draft then scores every depth and tree.
- **Passes along the text.** Most positions never begin a pass, so an average over positions is another quantity. In the test's extreme case it gives 3 tokens per pass where the decoder gets 5.
- **DFlash2 computed here.** Splash's tool writes its draft's candidates for the first cycle of a window only, and each window reads the whole text again. The FP32 reference gives every start from one capture.
- **One format for both drafts**, agreed with the work on the scalar reference in issue #48.
- **Each draft has its own cuts.** The rule holds for any odds the draft uses, and Splash does not cut its draft's at top_p. Each draft is reported at its best cut.
- **An upper limit for switching.** It chooses the better draft at each start with knowledge of the text to come. A small limit closes the idea without building a rule.
- **A check against Splash's draft.** [check_dflash.py](../../benchmarks/check_dflash.py) compares the FP32 guesses with the candidates that Splash's own tool writes for chosen starts.
- **Wrong guesses for issue #49.** [wrong_guesses.py](../../benchmarks/wrong_guesses.py) writes texts that continue with refused guesses. They stay within the first 512 reply tokens, because the scalar reference runs each one from its beginning.

## Validation

The tests enumerate a small decoder over every text and match the expected passes to 1e-12, for chains and trees. The acceptance rule matches an enumeration of every draw. DFlash2's rows and candidates match Splash's Python reference on a small random draft, and the 4-bit rounding equals MLX's. The sizes computed for both drafts match the file sizes and the memory Splash reports. No model ran.

On four cores of the cloud machine, the real sizes with random weights take about two minutes for 512 starts.
