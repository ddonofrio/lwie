# QWEN4-88 · What does a Qwen4 prompt wait for on the SSD, and what hides it?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts from 512 tokens on · **Opened.** 2026-12-25

## Reason

[Issue #201](https://github.com/ddonofrio/lwie/issues/201). A second visit of a text through the server is 75 to 161 ms faster than the first at 4,000 tokens, and LWIE trails Splash by about 0.155 s there ([issue #198](https://github.com/ddonofrio/lwie/issues/198)). The first guess was that the store lacks experts the first time.

## Explanation

| Field | Record |
| --- | --- |
| Observation | In two recorded prompts of 99,000 tokens the device is idle for 144.5 and 172.8 ms between its first and last command, and 46,434 groups of n-gram rows take 1.88 and 1.91 s. In repeated prompts of 4,000 and 32,000 tokens, whose rows are cached, it is idle for 0.3 to 3.9 ms |
| Mechanism | Block 1 adds the n-gram rows of every token. The pass sends block 0 and then waits for the rows of the whole first group. Later groups have theirs long before |
| Competing explanations | Absent experts. From 512 tokens on the pass reads all of them, whatever the text, so their number is the same in each visit (1,435 at 4,000 tokens). Those of the step after the pass cost about 4 ms: 16.7 and 17.3 ms at the first visit, 13.0 and 13.4 at the second. The other parts of a first visit are not known |
| Prediction | With its cached rows dropped, a prompt of 4,000 tokens takes 70 to 140 ms longer, and the wait for rows is most of that |
| Limit of the gain | The same prompt with cached rows |
| Control | `best` twice in the same process, arms in turns |
| Falsifier | `best` with dropped rows takes less than 20 ms more at 4,000 tokens |
| Decision | The arm with the soonest first token, at the lengths where it wins on both texts and loses nothing with cached rows |

## Forms

- `Options::lead`: the first half of the first group runs some blocks alone while the rows of the other half come. A prompt of one chunk goes in two halves
- `Options::rows_first`: the pass asks for the experts of the later blocks once the rows are there. Before, three rooms of 32 experts compete with the small reads from the first moment
- `Options::row_readers`: more threads for the small reads

## Evidence

- `the_order_of_the_first_group_changes_no_bit` passes in the emulation of the device: groups of one, two and three chunks, with `lead` from 0 to every block, at the start of a session and after 20 tokens. The emulation gives no times
- The records above are in `~/lwie-prompt-results/turn-2/long.tsv`, `~/lwie-prompt-results/turn-3/joint-99000.tsv`, `~/lwie-router-results/overlap` and `~/lwie-prompt-turn/late` on the Mac mini. One visit each at 99,000 tokens
- **Missing.** Every time of the new forms, and a prompt with dropped rows

## History

- 2026-12-25 · Opened from recorded runs. `plain_step prompt` drops the first visit of a text, so its published times up to 32,000 tokens leave this wait out.

## Next step

`plain_step prompt --cold-rows` on the Mac mini at 1,000, 4,000, 8,000 and 32,000 tokens, with two texts.
