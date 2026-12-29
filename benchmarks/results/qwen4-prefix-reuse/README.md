# The reused start of a Qwen4 prompt

[Back to the results](../README.md) · Journal entry [QWEN4-46](../../../.agents/investigations/qwen4-46.md) · [How the reuse works](../../../modules/apple-m5-pro/qwen4/prefix-reuse.md)

**A second turn of a conversation of 32,000 tokens gives its first token after 0.26 s, where a whole prompt takes 11.30 s.** One copy of the recurrent state is enough for this and shows no loss of generation rate, so it is on by default. Three copies serve more kinds of follow-up and cost 0.5% of the rate at that length. `prefix_snapshots` sets the number.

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
- Two copies were not timed enough to say.

## One copy

Later that day, with the smaller memory of [issue #241](../qwen4-memory/README.md) (commit `78b1162d1`). One copy takes 66 MB: 50 MB that this form leaves unused, and 16 MB from the expert store. Eight processes in the order `maam amma`, all accepted, three seeds each, whole prompts of the same kind with replies of 1,024 tokens. `m` has no copy and `a` has one. All replies were equal.

| Prompt, tokens | Copies | Expert slots | Missing experts of a process | Tokens/s of each process | First token of each process, s | Peak of a request, median (highest), GB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,037 | 0 | 9,376 | 1,163 | 168.1 to 168.4 | 1.427 to 1.432 | 18.79 (18.84) |
| 4,037 | 1 | 9,376 | 1,201 | 168.4 to 168.6 | 1.426 to 1.439 | 18.84 (18.88) |
| 32,033 | 0 | 9,361 | 1,870 | 189.3 to 190.2 | 11.240 to 11.268 | 19.06 (19.10) |
| 32,033 | 1 | 9,351 | 1,873 | 189.7 to 190.4 | 11.260 to 11.275 | 19.11 (19.16) |

- **No loss of rate is shown.** Neighboring processes differ by +0.12% in the mean at 4,037 tokens (+0.01 to +0.22) and by +0.16% at 32,033 (-0.14 to +0.45). Processes without a copy differ among themselves by 0.20% and 0.43%, so this is level and not a gain.
- **The first token** of a whole prompt came about 4 ms later at 4,037 tokens in the means, and the ranges overlap. New memory for the copy took 4 to 6 ms of each prompt, because the short prompt between two visits had given it back. LWIE now keeps the memory of one copy, so later prompts skip that. This change was not timed.
- **Missing experts** rose from 1,163 to 1,201 at 4,037 tokens, with equal slots. The likely cause is the short prompt before each visit. It gave the copy's memory back, so the store grew to 9,443 slots there and then dropped 67 experts for the long prompt. Without a copy it grew to 9,414 and dropped 38. These numbers come from the plan, not from a record. With the kept memory the store stays at 9,376 slots through such a pair of prompts and drops none, also by calculation.
- **Memory** grows by 0.05 GB. At 32,033 tokens the median is 0.99 GB above Splash's 18.12, and the highest request 1.04. Swap stayed at 709 MB.
- **Not measured:** longer contexts. By calculation a copy takes 39 slots at 100,000 tokens. The times of a second turn above are with three copies. By the plan, one copy stands where those turns started, so they should hold.

## A reply that comes back as other tokens

A client sends the last reply back as text, which can split into other tokens than the model wrote. Before 0.58.2-alpha such a second turn read the reply again. It now takes the tokens that the engine read ([the rule](../../../modules/apple-m5-pro/qwen4/prefix-reuse.md#where-a-prompt-starts)). One process before the change (`b2469a754`) and one with it (`7fdbea4a8`), one visit each, both accepted on 2026-12-28. Replies of 1,024 tokens, then a short new message:

| Tokens of the first prompt | Second turn | Read before | First token before, s | Read now | First token now, s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,020 | text | 1,087 | 0.487 | 21 | 0.105 |
| 4,020 | text and a seed | 1,088 | 0.478 | 1,088 | 0.482 |
| 32,052 | text | 1,088 | 0.495 | 21 | 0.090 |
| 32,052 | text and a seed | 1,088 | 0.483 | 1,088 | 0.489 |

- **The case is forced.** The first prompt went in as token IDs with its last word as single bytes, behind the copy. In natural replies of 1,024 tokens it came up in 86 of 971. One visit shows no spread, so only the large differences count.
- **A request with a seed** keeps the tokens of its text and starts at the copy, as before.
- **Memory** did not grow: a peak of 19.23 GB in both processes, equal slots, and swap flat at 629 MB. All 13 device tests of `prefix` pass.

## A reply that was cut inside white space

A token limit can cut a reply inside white space, which the chat template trims from the next prompt. Before 0.58.13-alpha such a second turn started at the copy. One process before the change (`aadce34e2`) and one with it (`319533f8e`), one visit each, both accepted on 2026-12-28. The mode `cut` of `turns` finds a place inside white space in a seeded reply and cuts the same reply there. The second turn has no seed.

| Tokens of the first prompt | Tokens of the reply | Read before | First token before, s | Read now | First token now, s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,213 | 918 | 989 | 0.409 | 20 | **0.080** |
| 32,000 | 326 | 408 | 0.280 | 20 | **0.097** |

- **The case is forced.** Of 1,130 recorded replies cut at 1,024 tokens, 15 ended so. One visit shows no spread, so only the large differences count.
- **The first turn does not change:** equal replies, and first tokens of 1.493 against 1.491 s and of 10.952 against 10.966 s.
- **Memory** did not grow: a peak of 19.26 GB before and 19.25 GB with it, and swap fell from 992 to 968 MB over the run. All 14 device tests of `prefix` pass.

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
