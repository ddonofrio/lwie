# Shorten the choice of blocks in long Qwen4 texts

Date: 2026-12-25

Past 2,051 tokens each row chooses 512 blocks of tokens. A prompt already scored them near in the matrix units, and then settled the open ones by exact scores ([issue #171](https://github.com/ddonofrio/lwie/issues/171), [QWEN4-75](../investigations/qwen4-75.md)).

- **The settling passes over most blocks.** `lwie_choice_near` leaves the highest and lowest possible scores of eight neighbors, so `lwie_choice_settle` skips the words that cannot reach the 512th. It took 9% off that stage of a real prompt of 32,000 tokens, 20 of 16,000 ms.
- **Passes choose their way.** `Choice` takes near scores for passes with many rows over a long text, where they won with made inputs. Both ways list the same blocks.
- **The plan counted the prompt's scores twice.** A prompt takes that room from the expert store. The part for the choice of blocks now holds what a pass needs, and the store has three slots more.
- **Values stored in fours stay out for now.** They took 15% off their stage, but their second copy cost expert slots, and whole prompts of 32,000 tokens did not gain.

Open: times of real passes with near scores, and the values in fours under the attention kernel of [issue #177](https://github.com/ddonofrio/lwie/issues/177).
