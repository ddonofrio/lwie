# Shorten the choice of blocks in long Qwen4 texts

Date: 2026-12-25

Past 2,051 tokens each row chooses 512 blocks of tokens. A prompt already scored them near in the matrix units, and then settled the open ones by exact scores ([issue #171](https://github.com/ddonofrio/lwie/issues/171), [QWEN4-75](../investigations/qwen4-75.md)).

- **The settling passes over most blocks.** `lwie_choice_near` leaves the highest and lowest possible scores of eight neighbors, so `lwie_choice_settle` skips the words that cannot reach the 512th. It took 9% off that stage of a real prompt of 32,000 tokens, 20 of 16,000 ms.
- **Passes choose their way.** `Choice` takes near scores for passes with many rows over a long text, where they win. Passes of 8 rows past 32,000 tokens take 2.1% less time on the Mac mini. The limit for 6 rows began at 24,000 tokens, where a real text loses 0.19 ms, and is now 48,000. Both ways list the same blocks.
- **The plan counted the prompt's scores twice.** A prompt takes that room from the expert store. The part for the choice of blocks now holds what a pass needs, and the store has three slots more.
- **Values stored in fours stay out.** With a second copy of the first values they win 1.4% at 99,000 tokens and lose at 4,000 and 32,000. Kept to the tokens after the first 4,096, they need no copy, but prompts still do not gain.

Open: passes of 6 rows near 48,000 tokens of a real text, where the limit comes from a line between two lengths, and all of these times again with the GPU clock controlled.
