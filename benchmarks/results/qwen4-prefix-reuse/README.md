# The reused start of a Qwen4 prompt

[Back to the results](../README.md) · Journal entry [QWEN4-46](../../../.agents/investigations/qwen4-46.md) · [How the reuse works](../../../modules/apple-m5-pro/qwen4/prefix-reuse.md)

**A second turn of a conversation of 32,000 tokens gives its first token after 0.26 s, where a whole prompt takes 11.30 s.** Keeping three copies of the recurrent state for this costs 0.5% of the generation rate at that length. So the reuse is off by default until the maintainer decides on that trade, and `prefix_snapshots=3` turns it on.

Measured on 27 December 2026 on a Mac mini with M5 Pro and 24 GiB, macOS, fan at its maximum, High Power, with LWIE at `fe5e96c21` through the SDK and the DFlash2 draft. The testbed of [the steady rule](../../steady.md) accepted all 13 processes. The mean GPU clock was 1,620 MHz.

## First token of a second turn

Four processes with three copies, eight readings of each row, medians with the range. The first turn is one user message with code and a reply of up to 200 tokens. The second adds that reply and a short request.

| Second turn | Tokens | Not read again | First token, s |
| --- | ---: | ---: | ---: |
| Goes on from the first | 32,220 | 31,936 | **0.259** (0.244 to 0.274) |
| The same, read whole | 32,220 | 0 | 11.296 (11.282 to 11.314) |
| The first reply was edited | 32,024 | 31,936 | **0.194** (0.187 to 0.203) |
| Goes on from the first | 4,994 | 4,736 | **0.211** (0.198 to 0.250) |
| The same, read whole | 4,994 | 0 | 1.757 (1.753 to 1.776) |
| The first reply was edited | 4,798 | 4,736 | **0.150** (0.133 to 0.160) |

The whole prompt comes after another request, so it shares nothing. Two prompts of the longer rows had one token fewer. Up to 10 ms of the first token went to taking back the copy and to the room for new ones.

## What the copies cost

Whole prompts with instructions, a user message, a tool call and its result, so that each makes all three copies. Each has a reply of up to 1,024 tokens. Eight processes in the order 3003 0330, four seeds each, equal in both arms. All replies were equal with three copies and with none, so the arms differ in cost alone. The first visit of each process is left out.

| Prompt, tokens | Copies | Expert slots | Tokens/s of each process | First token, median and range, s |
| ---: | ---: | ---: | ---: | ---: |
| 32,033 | 0 | 9,088 | 182.2 to 182.5 | 11.289 (11.261 to 11.349) |
| 32,033 | 3 | 8,992 | 181.4 to 181.5 | 11.304 (11.271 to 11.358) |
| 4,805 | 0 | 9,305 | 150.4 to 150.9 | 1.695 (1.682 to 1.734) |
| 4,805 | 3 | 9,189 | 150.3 to 150.5 | 1.708 (1.694 to 1.756) |

- **At 32,033 tokens the rate falls by 0.5%.** It fell with each of the four seeds, and the processes do not overlap. A reply of 1,024 tokens takes about 0.03 s longer.
- **At 4,805 tokens no loss of rate is shown.** The processes overlap.
- **The first token** comes 13 to 15 ms later in the medians, and the ranges overlap. Making room for the copies takes 13 to 26 ms and 4 to 16 ms before the first token is read.
- The copies take 96 and 116 expert slots. That is the likely cause of the lower rate, not tested apart.
- One and two copies were not timed.

## The same bits

- **Resumed prompts.** `plain_step … resume` compared the keys and values, the recurrent state and the scores of the real model with those of a whole prompt. No bit differs, for prompts of 9,000 tokens resumed at nine places and of 32,000 tokens at five. The commit is `f5f984eee`, which only repairs this check.
- **Seeds.** All 20 replies that have to be equal are equal, at temperatures 0 and 1. Three of them started from a copy.
- **Device tests.** All 34 of `prefix`, `prompt`, `draft_run` and `speculation_device` pass.

## Preparing a long prompt

Rendering and tokenizing a prompt of 100,030 tokens took 4.9 and 4.5 ms in the two visits of one process (`prepare_ms`). Its first token came after 36.96 and 37.38 s, read whole.

## Memory

The check of seeds reached a footprint of 19.30 GB, under the ceiling of 20.03 GB. Swap in use stayed at 434 MB there and did not grow in any timed part. The check of bits holds whole reference values beside the model, up to 24.41 GB, and raised swap from 434 to 1,209 MB. No request holds those.

## Limits

One Mac, one code text at two lengths, and one session. A conversation with other instructions, more turns or prose was not timed.

## Repeat it

[turn.sh](turn.sh) builds the commit under test and runs every part. [steady_turns.py](steady_turns.py) times the series. The top of each file says how to run it.
