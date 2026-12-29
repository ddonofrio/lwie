# Reusing the start of a prompt

[Back to the module](README.md) · Journal entry [QWEN4-46](../../../.agents/investigations/qwen4-46.md) · [Issue #94](https://github.com/ddonofrio/lwie/issues/94)

A follow-up turn repeats the conversation so far. The engine keeps the session of the last request and reads only the part of the next prompt that is new. [The plan](compute/src/prefix.rs) decides what a prompt reuses and runs on every machine. [The conversation](compute/src/speculation/conversation.rs) carries it out. On an Apple M5 Pro a second turn at 32,000 tokens gives its first token after 0.26 s, where the whole prompt takes 11.30 s ([report](../../../benchmarks/results/qwen4-prefix-reuse/README.md)).

## What can go back

Keys and values have a place for each position, so those of a shared start are still in memory. The draft keeps a window of its last 2,048 tokens. The recurrent blocks and the n-gram convolution have one state for the whole text, which cannot go back. A copy of it can.

| Part of a copy | Bytes |
| --- | ---: |
| The state of 30 recurrent blocks | 62,914,560 |
| The raw inputs of the last three tokens of each, which the taps read | 2,949,120 |
| The value rows and factors of the last nine tokens of the n-gram stage | 74,016 |

[The prompt pass](prompt-pass.md) writes a copy inside its chunk: the recurrent step stops at the position, copies the state and the raw rows, and goes on from them as another chunk would. The other stages keep their chunks, and a copy changes no bit of the prompt. `Engine::resume` waits for the commands that run, brings the state back, and lets the session forget the tokens after the copy.

## Where a prompt starts

1. **At the end of the text**, if the prompt repeats all of it. No copy is needed. A client that sends the reply back whole gets this, reasoning included.
2. **At the last copy inside the shared start.** A template that drops earlier reasoning, or an edited message, leads here.
3. **At its first token** otherwise.

A client sends the reply as text, and the same text can split into other tokens than the model wrote. In 86 of 971 recorded replies of 1,024 tokens, 8.9%, a piece that LWIE sent ends inside a token of the text read again. The IDs then part inside the reply. So [the plan](compute/src/prefix.rs) also compares the text: where the held tokens and the prompt spell the same bytes, `take_tokens` gives the prompt the held tokens, and it goes on from the end of the text. A control token equals its own ID only. Where the texts part, or the held one ends inside a token of the prompt, the prompt takes the held tokens before that place, so a copy near it still serves. Without this, one early reply in other tokens and another end of the last reply made a prompt of 126,151 tokens start from nothing. These prompts keep all their own tokens: one given as token IDs, one with a seed, and one that would outgrow the context. `prompt_tokens` counts the tokens that the engine used, which can be a few more than those of the text.

The template trims a reply, and a limit can cut one inside white space. The next prompt then lacks the end of what the engine read, and a state cannot go back. The rows of the last cycle are not in the state yet, so [the loop](compute/src/speculation/cycle.rs) (`Generation::end_at`) leaves out the tokens there that hold a part of that white space. In 1,130 recorded replies cut at 1,024 tokens this was one token in 15 and none in the others, so the next prompt goes on from the token before it. If an earlier cycle has read such a token, or the trimmed text splits into other tokens around the place, the prompt starts at a copy.

The last token of a prompt is always read, because its row gives the first token of the reply.

Copies can go to the end of the prompt, the end of the last user query and the end of the system instructions, in this order of preference. The second serves the next turn when the reasoning is dropped, and the third another conversation with the same instructions. A position moves back to a multiple of 64, so up to 63 tokens are read again. The default form of the recurrent state in [the prompt pass](prompt-pass.md), `state_joined`, takes 16 rows at once and sets its scales anew every 64 rows. The forms that go row by row, `state_sums` and `state_pairs`, allow every multiple of four, because four tokens share an index key in [the attention](attention.md). `Options::copy_step` tells which. Two copies are at least 256 tokens apart, and so is the first one from the start: a short prompt makes none. That distance is a choice without a measurement.

`prefix_snapshots` sets the number of copies, 0 to 8. **It is 1 by default**, the most that shows no loss of generation rate ([figures](../../../benchmarks/results/qwen4-prefix-reuse/README.md#one-copy)). One copy stands at the end of the prompt, or at the end of the last user query if that is less than 256 tokens before it. It serves the next turn of a chat and each step of a chain of tool calls. Three have all the places above, and cost 0.5% of the rate at 32,000 tokens. They also save the prompt when a new user message follows tool calls, and when another conversation starts with the same instructions; with one copy these are read again. 0 reuses nothing. With more, those of earlier prompts stay while the text still holds them.

## A request with a seed

A reply with a seed repeats on a fresh engine, so its prompt has to leave the same bits. A verify pass rounds differently from the prompt pass, and the text of a reply was read by verify passes. A request with a seed therefore starts only from copies that prompt passes alone led to. It also needs the draft's window as its own prompt would leave it: if a longer text has written over rows that the prompt would read, an earlier copy serves, or none.

The prompt pass then gives a row the bits that it has in a whole prompt. With a state that goes row by row this holds wherever the chunk around the row starts. With the default form, and the others in blocks, it holds for starts at a multiple of 64: a whole prompt starts at 0, a chunk has a multiple of 64 rows, and a copy stands at such a multiple. A prompt that goes on from a reply can start between them, and its rows then round in other places. Only requests without a seed see those rows, because one with a seed takes no copy from after a reply. The length of a prompt counts too: one of up to 511 tokens takes [a form of its own](prompt-pass.md), which rounds differently. So a request with a seed reads its last tokens in the form of its whole prompt, however few they are, and takes no copy of a prompt that had the other form. A request without a seed reads them in the faster form. What it leaves then serves no request with a seed, but for the tokens before them.

[The test](compute/tests/prefix.rs) compares keys, values, index keys, the recurrent state and the scores of two steps with a whole prompt, bit for bit, for parts of 0 to 138 rows after a copy, for last chunks of one and two rows, and for the three forms in blocks. Past 2,051 tokens, where [neighbors read one list of blocks](prompt-pass.md), it compares the rows of a prompt resumed at seven places. [`plain_step … resume`](compute/DEVELOPMENT.md#run-the-prompt-pass) does the same with everything that the real model leaves. [Another](compute/tests/draft_run.rs) shows that the guesses of the draft do not depend on the groups in which its rows arrive.

## Memory

A copy counts in [the memory plan](compute/README.md#memory-plan). The expert store makes room for it as it does for keys and values, 32 to 39 slots a copy. Up to about 45,000 tokens the first one costs the store 10 slots or fewer, because `short_saving` leaves 50 MB less unused for it. A copy is allocated when a prompt first needs it and serves later prompts. When a prompt has no place for it, the memory of one stays for the next prompt, and that of the others goes back. If the full context would leave the store too few slots beside a copy, the prompt goes without.

A session keeps the memory of its text between requests. A prompt that starts anew or goes back returns the extents past its own length.

## What a caller sees

The result has `cached_tokens`. `prepare_ms` covers the text of the prompt and its tokens, before the engine. `session_ms` covers what comes before the first new token is read: the session, the return to a copy and the room of new copies. A request at temperature 0 without a seed can go on from what verify passes left, so where two tokens are almost equal it can choose another one than a whole prompt would. Its prompt also keeps the tokens that the model wrote in place of those of the text, and that too can change the scores. An error or a lost pass drops the session, and the next request starts from nothing. As on Qwen3.5, when several clients share one daemon, the count and the latency reveal how much of a prompt matched the previous request, whoever sent it.
