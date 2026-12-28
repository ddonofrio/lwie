# QWEN4-99 · Should a prompt leave the experts of its last tokens in the store?

**Status.** Open · **Stage.** Written, off · **Scope.** First tokens of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro · **Opened.** 2026-12-28

## Reason

[Issue #271](https://github.com/ddonofrio/lwie/issues/271). Since [QWEN4-97](qwen4-97.md) the prompt pass gives the first token. It comes 9 to 17 ms sooner, but at 4,000 tokens the token after it takes 20 ms and not 12.7.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The pass runs absent experts from the memory they were read into. They take no slot |
| Mechanism | *Likely, not measured.* The plain step for the last token left its experts in the store, and the token after it uses many of them |
| The form | `Options::prime` with `Options::hand_over`: the pass converts the experts of the last rows into slots as it runs them |
| Its cost | Before each block of the last group the host waits for the routes. A group that reads its experts ahead does not wait otherwise |
| Prediction | Up to 7 ms less in the second token at 4,000 tokens, and 0 to 8 ms more in the first |
| Control | `0` keeps none, and `last-step` reads the last token by a step, in the same process |
| Falsifier | The step after the first token reads no more experts with `0` than with `last-step` |
| Acceptance | The first two tokens together take less, and the first one no more beyond the noise. If only some lengths win, only those |

## Evidence

None on the Mac yet. `an_answer_has_the_bits_of_the_last_row` reads prompts and turns with the experts of four tokens kept, and the bits stay.

## Next step

`turn.sh prime` in [the folder of its runs](../../benchmarks/results/qwen4-prompt-rows/turn.sh): 1, 16 and 64 tokens beside both controls, at 1,000 and 4,000 tokens and in a turn of 24.
