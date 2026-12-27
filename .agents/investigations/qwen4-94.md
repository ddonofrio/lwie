# QWEN4-94 · Must the first token of a Qwen4 prompt wait for the draft?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS with incoai's DFlash2 on Apple M5 Pro, prompts read through the prompt pass · **Opened.** 2026-12-25

## Reason

[Issue #198](https://github.com/ddonofrio/lwie/issues/198). A prompt of 4,000 tokens took 1.757 s to the first token through the server and 1.59 to 1.62 s in `plain_step prompt`, with the same kernels. The two did not run in one session or on one text.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The server adds 0.13 to 0.16 s at 4,000 and at 32,000 tokens. The template, the tokens and HTTP take about 5 ms of that |
| Mechanism | After the prompt pass the draft reads the captured rows of the last 2,048 tokens, in 32 commands that each wait for the one before. The first token needs none of it. Competing explanation: the server finds fewer experts in its store, because it reads another text than the one before |
| Prediction | 30 to 40 ms go behind the first token, an estimate |
| Control | The joined tree `aa447a2d`, against the same tree with the change |
| Inputs | Two visits for each process at 4,000 and one at 32,000 tokens, in the order old, new, new, old |
| Invariants | The reply keeps its tokens. The store takes back the 84 MB of the captured rows only after the draft has read them |
| Falsifier | The draft's part takes under 5 ms after long prompts |
| Decision | The change goes in when the draft's part is measured apart and the device tests pass |

## Evidence

- Code: [`start_prompt`, `Unread` and `Joined::after`](../../modules/apple-m5-pro/qwen4/compute/src/speculation/device.rs), and [the test](../../modules/apple-m5-pro/qwen4/compute/tests/speculation_device.rs) in which the guesser has read no row when the first token is known
- **The draft's part takes 16.6 to 17.6 ms after prompts of 4,000 and 32,000 tokens**, and 0.7 to 2.1 ms after short code prompts. The engine times it apart, as `draft_window_ms`. The prediction was too high.
- **The first tokens themselves do not resolve it:** 1,693 against 1,646 ms at 4,000 tokens, four visits each, and 13,418 against 13,100 at 32,000, two each. The visits differ by more than 17 ms.
- The work moves and does not go away, so a whole reply takes the same time. **A client sees it in the rate:** the time from the first to the last token grows by the part that the first token loses, about 0.3% of a reply of 1,024 tokens.
- **All commands at once.** The 32 commands of the window no longer wait for each other on the host. The device has the next one before one ends, and the window keeps its bits. On 2026-12-27 the draft alone read 2,048 made rows 40 times each way, mirrored in one process, with the fan at its maximum. Medians of four processes: 45.0 to 48.0 ms one after another and 21.6 to 23.8 at once.
- **What that does not show.** The GPU rested 30 ms before each reading and probably ran below its full clock (*not measured*), so both figures are higher than the 17 ms after a real prompt, and single readings differ by 2 to 4 times. Every process is accepted for its heat and its fan, and no half second was busy enough to read the clock. The gain after a real prompt is not timed.
- **The rest of the 0.15 s is probably the store** (*not shown*). The second visit of one text took 75 to 161 ms less than the first in all four processes.
- **Missing.** The runs of the whole server are from 2026-12-25, before [the fan was held](../../benchmarks/steady.md).

## History

- 2026-12-25 · Opened and measured in the joined tree.
- 2026-12-27 · Moved onto main after the pull requests that own its files. The 32 commands go to the device at once.

## Next step

None for the order. Wider products for the draft's window would shorten the reply by a part of the 17 ms, because its kernels decode the matrices again for every eight rows.
