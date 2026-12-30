# MTP-04 · Feed the prediction head during the reply

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen3.5 on Apple M5 Pro, one request with MTP, prompts of up to 16,384 tokens · **Opened.** 2026-12-30

## Reason

The adaptive loop of the module starts with an empty head cache, so the head drafts without seeing the prompt. [Issue #294](https://github.com/ddonofrio/lwie/issues/294) timed prompts that feed the head on their way:

- After the first token they gain on all six texts of prose and conversation. Whole greedy replies of 4,096 tokens took 0.2 to 7.0 s less, and five of six sampled replies of 1,024 took 0.3 to 1.2 s less.
- The first token comes 0.35 to 0.5 s later on every text.
- Code loses 0.6 to 1.0 s. Nearly every draft is accepted there without the prompt, and a fed head drafts more slowly, since its attention reads the prompt too.

The coordinator asked for a form that feeds the head during the reply, once few drafts are accepted. The first token then stays where it is, and code pays nothing.

## Explanation

**What the head needs.** Each K/V slot of the head comes from a token and the final hidden state of the position before. A prompt without a head stops its last layer at the K/V, so those hidden states do not exist after it, and running the prompt again would cost as much as the prompt.

**What the prompt keeps.** The residual that enters the last layer, 16 KiB a position. Each block copies its rows as its last work. The serial steps at the end copy their final hidden state instead. The memory is one buffer that stays between requests, with room for the next turns of a conversation: 256 MiB after a prompt of 10,000 tokens, which is also the most.

**What runs later.** For each block of the prompt: the last layer from the kept rows over the K/V that the prompt left in the cache, then the head's catch-up of a prompt that feeds it. It only reads the trunk's caches, so the trunk rounds as before. The [test of the blocks](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) shows the same dispatches as in a fed prompt after the attention's K/V.

**How the head keeps drafting.** The reply's slots start after the free slots of the prompt, and the attention reads from there. One full block of the prompt (2,048 positions) runs between two cycles, five pieces at 10,000 tokens. After the last one the attention reads from slot zero. Nothing moves.

**When.** `LateTrigger` in [mtp.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp.rs) looks at windows of 32 drafts that passes carried (`LATE_WINDOW`). It feeds the head when both hold:

- Less than 70% of them were accepted (`LATE_ACCEPTED`). With an empty head the timed replies have 28 to 42% on prose and conversation and 99% on code, so the threshold lies far from both.
- At least one token is still to come for 16 positions of the prompt (`LATE_POSITIONS`), 625 tokens at 10,000. Feeding cost about 0.05 ms a position and returned 0.2 to 2.5 ms a token after it. This bounds the loss by the longest length of the reply, which can still end earlier.

**Prediction.** Code keeps today's time within noise. Prose and conversation keep today's first token and gain most of what a fed prompt gains after it, less the 0.35 to 0.5 s of the feed.

**What can refute it.** The copies or the buffer move the first token by more than the noise. The first request pays for the new buffer, so it needs its own figure.

**Limits.** Off for prompts above 16,384 tokens, prompts in stretches, several sequences and an eager catch-up. A resumed prompt keeps the rows of the part it shares with the last one, but feeds the head everything again.

## Evidence

- Code: [native_late.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_late.rs), [mtp_session.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs), [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs), [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs)
- Host tests: `late_tests` in mtp.rs, and `a_late_feed_finishes_every_block_as_a_prompt_that_feeds_the_head` in prefill.rs, which compiles for macOS and ran on Linux in a copy of the crate.
- Device test, not run: `a_late_feed_leaves_the_cache_of_a_fed_prompt_and_the_same_reply` in mtp_session.rs.
- Timing, not run: `request_times_by_prompt_mode_and_vocabulary` in [fixed_mtp.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/fixed_mtp.rs), arm `late@context:16384`.
- Figures of the fed prompt: [issue #294](https://github.com/ddonofrio/lwie/issues/294) and its raw files on `claude/project-thread-nj20oc`.

## History

- 2026-12-30 · Opened after the timed runs of issue #294 and their review. The form is written and off. `LWIE_MTP_PREFILL=late` selects it in the console and the tests, and the module never does.

## Next step

Run the device test, then time the nine texts of issue #294 at 1,024 and 4,096 tokens, greedy and sampled, against today's default. If it gains on prose and conversation and code stays level, `State::open` of the module calls `set_late_feed(true)`. If the first token moves or code loses, the constants or the form are at fault, and the code goes after a review.
