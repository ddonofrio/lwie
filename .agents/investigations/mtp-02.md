# MTP-02 · Tune the adaptive MTP loop

**Status.** Unrecorded · **Stage.** Device test · **Scope.** Compute library only, reached from checks and console helpers · **Opened.** before 2026-12-20

## Reason

Reconstructed from code: a drafted token is worth its cost only when the head is cheap and often right. The loop needed prices for each piece.

## Explanation

Recorded prices and decisions, all from code comments:

- **Draft cost.** One head layer costs about 1.0 ms and an exact vocabulary step 3.2 ms, against a plain step of 31 ms.
- **Draft vocabulary.** Variants `exact`, `high:N` and `context:N` score a subset. When more than 10% of 64 judged drafts are rejected at a token outside the subset, the next window drafts over the full vocabulary.
- **Prompt feed.** Feeding the head during prefill cost 125 ms at 3,000 IDs and returned 2.4% to 3.5% at 512 tokens. At 50,000 IDs it cost 3.3 s for 2 to 6 points of acceptance, which 1,024 tokens did not repay. `Auto` therefore feeds prompts of at most 8,192 IDs.
- **Catch-up.** `LWIE_MTP_CATCH_UP` selects lazy or eager. `mtp_measure_switch` compares them with A/A noise.
- **Prepared vocabulary scorer.** An optional entry point, checked for row order and state.

The adaptive loop `generate_mtp` is separate from the fixed-depth path of [MTP-01](mtp-01.md) and is absent from the plugin.

## Evidence

- Code: [mtp_session.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs), [mtp.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp.rs), [mtp_prepared_vocab.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_prepared_vocab.metal)
- Checks in mtp_session.rs: `mtp_measure_against_plain_and_lookup`, `mtp_measure_switch`, `measure_prefill_feed_cost`, `measure_prefill_feed_rate`, `measure_draft_cost`, `lazy_catch_up_leaves_the_eager_cache`. Also [mtp_prepared_vocab_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_prepared_vocab_check.rs)
- **Missing, and closed as such.** The hypothesis record, the raw measurements, the builds compared and the decision. The numbers above come from code comments and were not rerun.

## History

- 2026-12-23 · Backfilled from code. Closed as Unrecorded by maintainer decision: the missing record stays missing and the technique stands as shipped.

## Next step

None is required. This entry is closed. A contributor who wants a measurement opens a new entry. A suggested starting point follows.

Rerun `mtp_measure_against_plain_and_lookup` on the benchmark prompts and publish rates and acceptance before any decision to move MTP into the service.
