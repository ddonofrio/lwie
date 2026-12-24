# Measure the two DFlash2 drafts of Qwen4

The [comparison of drafts](2026-12-24-qwen4-drafts.md) had tools and no figures. This change adds [the first ones](../../modules/apple-m5-pro/qwen4/prediction-block.md#guesses-kept), for RadixArk's draft, which the maintainer's launch uses, and for incoai's, which Splash now ships. The investigation is [QWEN4-16](../investigations/qwen4-16.md).

## Decisions

- **Each draft at its best cut.** Splash does not cut its draft's odds at top_p. A cut of 0.9 helps both chains, and incoai's trees do best without one.
- **A check against Splash's draft.** [check_dflash.py](../../benchmarks/check_dflash.py) compares the FP32 guesses with the candidates that Splash's own tool writes for chosen starts.
- **Wrong guesses for issue #49.** [wrong_guesses.py](../../benchmarks/wrong_guesses.py) writes texts that continue with refused guesses. They stay within the first 512 reply tokens, because the scalar reference runs each one from its beginning.

## Validation and open work

The runs used the reference Mac with Splash's server stopped. Nothing here is a speed. Scoring one draft on four replies took about 250 seconds on the CPU. The raw records stay on that Mac in `.build/qwen4-drafts-evidence`. The prediction block's guesses are still missing.
