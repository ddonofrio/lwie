# Copy guesses for Qwen4 from the request's own text

[Issue #122](https://github.com/ddonofrio/lwie/issues/122) asked for guesses that come from the text itself. Where its last tokens occurred before, the tokens that followed them are guesses beside the draft's. [The note on the loop](../../modules/apple-m5-pro/qwen4/speculation.md#guesses-copied-from-the-text) explains the rules, and [QWEN4-53](../investigations/qwen4-53.md) holds the hypothesis.

## Decisions

- **The copied token is tested before the drawn ones**, and the draft draws from what is left. A row then never tests the same token twice, and with one drawn child it keeps some guess at least as often as before.
- **The loop owns the index.** `Speculation::read` takes the text after each cycle, so neither the engine nor the draft knows of it.
- **The chance of a copied token is learned apart** from the draft's, because it follows from the match and not from the draft's odds.
- **Copies wait until the text repeats.** On ordinary replies a match of 3 or 4 tokens loses in the replay, and a match of 6 gains less where the text repeats. A trial of each copy against the text costs no row, so the switch keeps both.
- **It is off by default.** The replay of issue #121 and a comparison on the Mac mini decide.

## Validation and open work

The tests go over every draw of small models with copied tokens that are candidates and others that are not, and compare the index with a plain search. A device test keeps all 16 rows of a pass and copies from a prompt that repeats. It passes in the emulator that runs the Mac code on Linux, and has not run on Metal.
