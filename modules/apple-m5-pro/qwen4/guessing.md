# Which guesses are worth their time

[Back to the module](README.md) · Investigation [QWEN4-52](../../../.agents/investigations/qwen4-52.md) · [The speculation loop](speculation.md) · [How the replay works](../../../benchmarks/qwen4-replay.md)

[Issue #121](https://github.com/ddonofrio/lwie/issues/121) asked which ways to guess save time with LWIE's own costs. The answers come from a replay of the loop over recorded replies.

**Every time here is modeled and none is measured.** The tokens and rows come from eight recorded replies of 1,024 tokens, four sampled and four at temperature 0. The milliseconds come from tables that add up kernels measured alone. The loop on the Mac has the last word, and [QWEN4-42](../../../.agents/investigations/qwen4-42.md) will compare them.

## Answers

**How far the model is from the Mac:** within 4% on three prompts and 10% low on the fourth ([below](#against-the-first-run-on-the-mac)). Every comparison is paired on the same texts and draws. That removes the noise of the draws and not an error in the table of costs, so a difference under 1% is a hint and not a result.

Speed is tokens per millisecond. "The loop" is four children, every candidate of the draft and any number of rows up to 16.

| Question | Answer |
| --- | --- |
| **What does the loop give?** | With the middle table, 2.42 tokens and 3.70 rows a cycle and 8.08 ms a token when sampling, 7.26 with the low table and 9.23 with the high one. At temperature 0 it is 2.71 tokens, 3.95 rows and 7.34 ms |
| **How many rows are best?** | Let the loop choose, up to 8. A limit of 8 costs nothing. A limit of 4 costs 2.2% to 2.8% when sampling and 6% to 7% at temperature 0, and a limit of 2 costs 13% to 21% |
| **Which floor, cut and children?** | A fixed floor of 0.25 to 0.30 is the best one, and at most 0.9% better than the loop's own choice. The draft's odds need no cut. Two to six children give the same within 0.8%. One child gives the same when sampling and costs up to 2.7% at temperature 0 |
| **Any number of rows, or a size before the draft?** | The same within 0.2% |
| **What is one more point of the first guess worth?** | About 0.6% of speed when sampling and 0.95% at temperature 0. With Splash's line it is 0.9% and more, so the first guess carries less of the gain here |
| **The model's own block for the first guess?** | 3.4% faster when sampling and 4.3% at temperature 0 before its cost, for 5 points more of first guesses kept. It takes 594 MB. **Out:** beside the draft it adds [0.39 ms a cycle when sampling and 0.44 at temperature 0](../../../benchmarks/results/qwen4-own-block/README.md#its-time-beside-the-draft), measured with a stand-in, and by the middle of the model nothing is left. Cheaper forms lose more than they save ([#144](https://github.com/ddonofrio/lwie/issues/144)) |
| **Switching between the two drafts?** | −0.4% to +0.3%, and [no kind of text gains](#the-rules-that-are-out). **No ticket** |
| **Leftover guesses, or no draft after poor cycles?** ([#124](https://github.com/ddonofrio/lwie/issues/124)) | Every rule loses or does nothing, [for each kind of text](#the-rules-that-are-out) |
| **Guesses copied from the text?** ([#122](https://github.com/ddonofrio/lwie/issues/122)) | A file written again with an edit: +44% to +49%. Prose with an edit: +18% to +24%. Nothing on text that does not repeat |

## A change that gains: the chances of a drawn guess

The loop gives a row to a guess by its chance of staying, and learned that chance from the draft's odds and the level alone. That is right at temperature 0. When sampling it is wrong in both directions. A drawn guess is kept with min(1, p/q), so an unlikely first child often stays: 36% of those expected at 15%. A later child is only tested after the target refused all before it: 26% stayed of those expected at 48%.

[The chances](compute/src/speculation/chances.rs) now have a slope for the first child, one for the later ones and a constant for each place. The start values are a fit on the four sampled texts. The same rows then go to better guesses.

| Table | Before, ms a token | After | Speed |
| --- | ---: | ---: | ---: |
| Dense products at once | 7.19 | 6.89 | +4.3% |
| Each waiting for the one before | 8.32 | 7.96 | +4.5% |
| Design, middle | 8.50 | 8.07 | +5.3% |

Fitted on three texts and scored on the fourth, the gain is 4.2% with the first table and 4.5% with the second. With Splash's start values in the new form it is 3.3% and 3.9%, so most of it comes from the form. Temperature 0 does not change.

## With the first measured passes

The [verify pass](verify-pass.md) has now been timed at every size from 1 to 16 rows, on a repeated text with almost no missing expert. [The table](../../../benchmarks/replay/costs-measured.json) takes those times. The draft at 1.4 ms and the commit with the loop's own work at 0.3 ms are still estimates, so **the results below are modeled too**. [A second table](../../../benchmarks/replay/costs-measured-misses.json) adds 0.17 ms a row for the experts that a long reply misses.

The cost of a row is not even: the third row takes 2.5 ms, the eighth 0.5 and the ninth 2.4. A rule that asks of each row what that row adds, times the recent tokens per millisecond, is better than the loop's one line for all rows.

| Rule | Sampled | Sampled, with misses | Temperature 0 | Temperature 0, with misses |
| --- | ---: | ---: | ---: | ---: |
| The loop | 8.25 ms | 8.54 ms | 7.45 ms | 7.71 ms |
| Up to 8 rows | +0.1% | +0.1% | 0.0% | −0.1% |
| Each row by its cost, 0.09 tokens a ms | +1.3% | +0.3% | +2.7% | +1.4% |
| 0.10 | +1.5% | +0.8% | +3.4% | +2.4% |
| 0.11 | +1.6% | +1.2% | +3.2% | +2.5% |
| 0.12 | +1.4% | +1.2% | +2.3% | +1.9% |
| 0.13 | +1.2% | +1.2% | +1.6% | +1.4% |
| 0.14 | +0.9% | +1.1% | +0.8% | +0.8% |
| 0.12, up to 8 rows | +1.4% | +1.2% | +2.3% | +1.9% |
| 0.12, 2 children | +1.3% | +1.1% | +2.3% | +1.9% |
| 0.12, 3 children | +1.4% | +1.3% | +2.5% | +2.1% |

A sibling brings fewer new experts than a deeper row. [Pricing it apart](row-price.md) gains 0.2% to 0.4% more when sampling and nothing visible at temperature 0.

The loop now asks this of each row and learns the rate and one factor on the table from its own cycles. Its learned rate settles near 0.123 when sampling and 0.137 at temperature 0, above the best one. With 0.9 of the learned rate the gains over the old line are +1.3%, +0.9%, +2.5% and +2.2% in the order of the table, against +1.1%, +0.8%, +2.0% and +2.2% with all of it. Part 0.7 gives +1.1%, +0.2%, +1.8% and +0.7%, and a longer memory of 67 or 200 cycles changes nothing clear.

## Against the first run on the Mac

The loop ran on the Mac mini on 2026-12-24 (commit b67ee5a5, launch sampling, two visits a prompt). With [its cycle times](../../../benchmarks/replay/costs-cycle.json) and its rule for rows, the replay of our recorded replies to the same prompts gives:

| Prompt | Tokens a cycle, replay | Mac | Tokens/s, replay | Mac |
| --- | ---: | ---: | ---: | ---: |
| code | 2.74 | 2.78 | 129.0 | 128.2 |
| code-new | 2.64 | 2.99 | 125.2 | 139.0 |
| prose | 2.16 | 2.11 | 108.6 | 104.8 |
| prose-new | 2.39 | 2.42 | 116.2 | 116.1 |

Three of four are within 4%. The replies are not the same ones, and code-new differs in tokens a cycle, not in time. The replay's cycles are 1% to 2% shorter, because medians leave out the slow ones.

**The rate of a row, modeled.** A learned rate with a share of 0.8 to 1 and a fixed rate of 0.10 to 0.12 tokens a ms all lie within 0.3% when sampling. At cycles 10 ms longer the fixed 0.11 loses 1.5%, and at cycles 3 ms shorter 0.2%. So a fixed rate costs a seeded request nothing today, and the learned one is the safer default.

**With the faster passes of 2026-12-25** ([modeled cycles](../../../benchmarks/replay/costs-joined.json), 12.1 to 23.5 ms a pass) the fixed rate for seeded requests rises from 0.11 to 0.14. It gives 0.7% more speed when sampling and 1.7% at temperature 0. From 0.13 to 0.15 nothing changes by more than 0.1% when sampling, and the learned rate gives the same. Four children, seven levels and the factor 0.75 stay the best. The loop then checks 5.0 rows a cycle when sampling and 5.8 at temperature 0.

**With whole cycles in the table.** The paired run of issue 90 gave the median cycle for each number of rows ([17,659 cycles](../../../benchmarks/replay/costs-paired.json), commit beedbd15). The modeled cycles lie within 0.3 ms of them up to 8 rows. A loop that prices its rows with these cycles instead of the passes alone is modeled 0.6% faster when sampling (95% interval 0.4 to 0.7) and 1.3% at temperature 0 (0.5 to 2.3). The eighth row costs 1.2 ms in a cycle and 0.6 in a pass alone. Part of that may be the text and not the row.

**In long contexts.** A further row takes 0.26 ms more at 8,000 tokens than at 1,000, 0.38 at 32,000 and 0.48 at 97,000, where its missing experts add about 0.5 more (issue 189). The loop learns a factor on its table, but the limit of that factor stands on the mean time over the mean of the table. Once the table holds whole cycles, the limit binds: the modeled loop checks 4.93 rows at every length. A limit that leaves the time of one row out of the table's mean lets it learn. With that and the length in the table, the loop is modeled 2.7% faster at 97,000 tokens (95% interval 2.1 to 3.2 when sampling) and 0.7% at 32,000 (0.4 to 0.9). At temperature 0 only 97,000 tokens show a clear gain, 2.8% (1.5 to 4.1). With the length already in the table the new limit adds only 0.2% to 0.5% at 97,000 tokens. The factor then has a median of 1.3 there and passes 3 in under 0.01% of the cycles, even with misses in bursts, so a highest factor of 3 costs nothing. The first rate stays at 0.14. The replayed texts are short, so the acceptance at these lengths is not known.

**The Mac did not confirm this gain.** Measured on 2026-12-26 on the steady testbed, the loop with both changes runs at 0.991 of the speed without them at 97,000 tokens (95% interval 0.955 to 1.028), 0.982 at 32,000 (0.945 to 1.021) and 1.000 at 4,000. The interval at 97,000 tokens still holds the modeled 2.7%, so the run neither shows a gain nor rules it out. The changes stay out of the loop.

**Prose against code.** On the Mac prose keeps as many tokens a cycle as Splash, 2.08, and code 15% more. Splash checks 3.8 rows a cycle in prose and 3.5 in code, and the loop 3.6 and 4.6. At Splash's rows the replay gives the same gaps, 0% and 14%. So the gain in code comes from more rows, and in prose more of them would not pay. [Issue #54](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8048993526) has the four causes apart and what would raise prose.

## The rules that are out

Speed against the loop, modeled with [whole cycles](../../../benchmarks/replay/costs-paired.json), 256 replays of each text. The first figure of a cell is for short contexts. The second is with the costs of 97,000 tokens, misses included. Its texts are the same short ones, because no long text was recorded.

| Rule | Code, sampled | Prose, sampled | Code, temperature 0 | Prose, temperature 0 |
| --- | ---: | ---: | ---: | ---: |
| Leftover guesses from 0.9 | −4.7%, −4.3% | −3.7%, −3.3% | −6.2%, −6.5% | −3.8%, −3.8% |
| Leftover guesses from 0.99 | −2.2%, −2.1% | −1.5%, −1.3% | −2.8%, −3.6% | −1.4%, −1.9% |
| No draft under 0.5 kept guesses | 0.0%, 0.0% | 0.0%, 0.0% | 0.0%, 0.0% | 0.0%, 0.0% |
| No draft under 1 | 0.0%, −0.1% | −0.2%, −0.4% | 0.0%, 0.0% | 0.0%, −0.3% |
| No draft under 1.5 | −0.7%, −1.1% | −2.9%, −3.3% | 0.0%, −0.3% | −2.8%, −1.8% |
| Switch drafts, trial every 8 cycles | −0.4%, −0.7% | −0.4%, −0.3% | −1.1%, −0.1% | −1.2%, −0.8% |
| Switch drafts, trial every 32 cycles | −0.5%, −0.5% | −0.3%, −0.3% | +0.5%, −1.3% | −0.9%, −0.6% |

Each cell is the mean of two texts. The one gain, +0.5%, comes from one text at temperature 0 and turns into a loss with the other costs, so it is noise. "Out" stands for what was tested: replies of 1,024 tokens to short prompts.

## Better odds for the guesses

[Issue #140](https://github.com/ddonofrio/lwie/issues/140) asks whether other odds on the draft's 16 candidates keep more guesses. **All speeds are modeled** ([QWEN4-61](../../../.agents/investigations/qwen4-61.md)), with the misses and 0.11 tokens a ms.

When sampling, 95.1% of the target's odds fall on the 16 candidates at the first place, and one guess is kept 70.6% of the time. At places 2, 3, 4 and 7 it is 83.6%, 76.9%, 70.1% and 57.3% against 58.8%, 53.4%, 48.8% and 38.9%. Odds fitted on three texts and scored on the fourth close little of the gap. A temperature alone gives 0.4 points at the first place. The spread of the scores, the tokens and pairs of the text so far, the target's odds at the last two places and the draft's last three runs add nothing to that. The model's own block gives 5.1 points.

What is best for one guess is not best for a tree. One guess wants the scores times 1.2 to 1.4, and the tree wants them flatter:

| Scores times | Sampled | | Other arms, sampled | |
| --- | ---: | --- | --- | ---: |
| 0.3 | −9.2% | | 0.75 with 1 child | −1.9% |
| 0.5 | −0.7% | | 0.75 with 3 or 6 children | +0.8%, +0.7% |
| 0.6 | +0.4% | | 0.75 with a cut at 0.9, 0.95, 0.98 | −0.7%, −0.6%, −0.2% |
| 0.7 | +0.8% | | 0.75 more for sure rows, or less | +0.7%, +0.6% |
| **0.75** | **+0.8%** | | 0.8 at the first place, 0.7 later | +0.8% |
| 0.8 | +0.7% | | RadixArk with 0.75 | +0.4% |
| 0.9 | +0.3% | | Half block | +2.9% |
| 1.1 | −0.5% | | Half block with 0.75 | +3.4% |
| 1.2 | −1.0% | | Product with the block | +2.9% |
| 1.5 | −2.2% | | Product with the block and 0.75 | +3.9% |

**The row after a refused guess adds nothing.** The pass also computes the target's odds after a guess that it refuses, and the loop throws them away. They stand at the place of the next cycle's first guess, but after another token. At 80 such places of the four texts, the draft alone keeps 56.6% of one guess with a factor of 1, the largest tried here. With those odds mixed in, fitted on the other texts, it keeps 56.1%. Alone they keep 23.4%, and in 58% of the places they do not list the text's token at all. 80 places cannot show a gain under about 3 points, and even the best mix in hindsight has only 1.1 points over the draft.

**0.75 was chosen on the four texts that score it.** Chosen on three texts and scored on the fourth, with the whole cycles, the factor gives 0.6% on average, as much as on all four, but nothing on one of them. The share of 0.9 of the learned rate and the long match of 16 were chosen on their own texts too and have no such check.

At temperature 0 the odds only order the guesses, and 0.75 loses 0.7%. The loop therefore takes 0.75 at temperature 1, less of it below, and none at 0. The part for temperatures between 0 and 1 is a choice that no record tests.

The block's gain is before its cost. It breaks even at 0.65 ms more a cycle, its run and the experts it displaces together.

## Copied guesses

A match is a run of at least three last tokens that occurred earlier. These replies have one in 2% to 13% of their cycles. Four sampled replies of 12,000 tokens have one at 9% to 18% of the first 1,024 positions, and at 28% to 45% after 8,192.

[Splash's start table](speculation.md#guesses-copied-from-the-text) was fitted at temperature 0. On sampled prose it expects 9.4 of 19.5 first copies to stay, and 3.2 do. These shares were counted in the four long replies, without the part of one that repeats itself forever:

| Match | First copied token | Second | Third and fourth | Fifth to eighth | Later |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 36% | 48% | 54% | 64% | 74% |
| 4 to 7 | 50% | 57% | 63% | 68% | 83% |
| 8 to 15 | 70% | 72% | 75% | 82% | 89% |
| 16 to 31 | 87% | 89% | 90% | 95% | 95% |
| 32 to 63 | 97% | 97% | 97% | 96% | 96% |
| 64 | 99% | 98% | 98% | 99% | 99% |

A sampled request [starts from them](compute/src/speculation/copies.rs). Speed against the loop without copies, middle table:

| Shortest match | Sampled, Splash's start | Sampled, own start | Temperature 0 |
| --- | ---: | ---: | ---: |
| 3 | −0.4% | −0.1% | −0.7% |
| 4 | −0.2% | −0.1% | −0.5% |
| 6 | −0.1% | +0.1% | −0.1% |
| 8 | 0.0% | 0.0% | −0.2% |
| 3, counts carried between replies | −0.4% | −0.1% | −0.6% |
| 4, counts carried between replies | −0.2% | −0.1% | −0.4% |

The 95% intervals are about 0.15% wide to each side when sampling and 0.5% at temperature 0. The loop pays for a copied row only when its chance pays, so where a text repeats it can use them.

**Replies that repeat.** Splash answered [three requests](../../../benchmarks/replay/repeats-requests.json) on the Mac mini on 2026-12-25, without reasoning: a code file with a small edit (605 tokens), prose with an edit (431) and a new table (934 and 1,000). Both edits have the same reply at temperature 1 and 0, so these are four texts. Speeds are modeled with [the loop's cycle times](../../../benchmarks/replay/costs-cycle.json) against no copies:

| Rule | Code edit, sampled | Prose edit | Table | Code edit, temperature 0 | Prose edit | Table |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Match of 3, always | +49.1% | +22.8% | −0.9% | +47.7% | +21.8% | +0.3% |
| Match of 6, always | +48.7% | +23.0% | −1.1% | +48.2% | +21.8% | −1.2% |
| [Switch](speculation.md#guesses-copied-from-the-text), long match is 32 | +44.1% | +21.0% | +0.1% | +43.7% | +18.2% | −1.3% |
| **Switch, long match is 16** | **+45.8%** | **+23.6%** | **−0.2%** | **+45.0%** | **+22.8%** | **−1.6%** |
| Switch, long match is 8 | +48.1% | +22.4% | −1.2% | +47.7% | +21.8% | −1.4% |

- On ordinary replies the three switches lie within 0.2% of no copies, inside the noise.
- An edit fills passes of 14 rows and keeps 13 tokens of each. Passes that large had almost no cycles in the first run on the Mac, so the size of these gains rests on the times of the verify pass alone.
- Trust after shorter trials (1 or 2 tokens) loses 1% to 3% on the sampled table. Counts carried between replies gain nothing clear.
- 16 was chosen among 18 forms on these texts. Its lead over 32 is small. With the faster passes it stays: +41.3% and +41.2% on the code edit, +20.0% and +21.0% on the prose edit.
- **Measured on the Mac mini** in the joined engine (45ec8830, long match 32, 4 visits of one edit request, sampled): 315.8 tokens/s without copies, 435.7 with the switch (+38%) and 390.7 with a match of 6 always. The replay does not show why the last one falls behind. Cycles of 16 rows took 29 ms there, and the modeled ones take 26.

## Check of the tool

With passes that all cost the same, the replay gives the tokens per pass of [drafts.py](../../../benchmarks/drafts.py).

| Fixed shape, sampled | Replay | drafts.py |
| --- | ---: | ---: |
| Chain of seven | 2.626 | 2.627 |
| Chain of three | 2.365 | 2.367 |
| One guess | 1.699 | 1.698 |
| Two tries of one guess | 1.788 | 1.786 |
| Three tries of one guess, no cut | 1.845 | 1.843 |

## Every arm

Speed against the loop with any number of rows. Differences under 0.3% are noise. The files in `benchmarks/replay/` have [the exact arms](../../../benchmarks/replay/arms-questions.json) and [the sources of each table](../../../benchmarks/replay/costs-design-middle.json). "At once" and "waiting" add the kernels of PR #77 and PR #101. The design's tables add the measured expert step of PR #106 to the parts in issue #54, with 16 rows on the line from 4 to 8. "Ideal" mixes the target's own odds into the first guess, which no draft can do.

### Sampled, against the loop with any number of rows

| Arm | At once | Waiting | Design, low | Design, middle | Design, high |
| --- | ---: | ---: | ---: | ---: | ---: |
| loop, size chosen first | +0.0% | +0.0% | +0.2% | +0.2% | +0.1% |
| loop, any number of rows | 6.893 ms | 7.963 ms | 7.262 ms | 8.078 ms | 9.226 ms |
| plain steps | -44.6% | -43.2% | -41.4% | -40.6% | -38.5% |
| cut 0.95 | -0.9% | -0.9% | -0.1% | -0.1% | +0.1% |
| cut 0.9 | -1.3% | -1.3% | -0.6% | -0.6% | -0.6% |
| 1 child | -0.5% | -0.5% | +0.1% | +0.3% | +0.2% |
| 2 children | +0.2% | +0.2% | +0.0% | +0.1% | +0.0% |
| 3 children | +0.1% | +0.0% | -0.0% | +0.1% | +0.0% |
| 6 children | +0.2% | +0.1% | +0.0% | -0.0% | -0.0% |
| RadixArk | +0.5% | +0.4% | +0.1% | +0.3% | +0.2% |
| floor 0.05 | -5.2% | -2.9% | -15.2% | -14.9% | -20.3% |
| floor 0.10 | -0.7% | -0.1% | -5.1% | -5.1% | -8.2% |
| floor 0.15 | +0.2% | +0.2% | -1.8% | -1.8% | -3.6% |
| floor 0.20 | +0.0% | -0.0% | -0.3% | -0.3% | -1.2% |
| floor 0.25 | -0.7% | -0.6% | +0.1% | +0.2% | -0.2% |
| floor 0.30 | -1.5% | -1.2% | +0.1% | +0.3% | +0.4% |
| floor 0.40 | -4.1% | -3.4% | -1.4% | -1.0% | -0.4% |
| leftover always | -9.9% | -10.2% | -10.0% | -8.9% | -8.0% |
| leftover from 0.5 | -7.7% | -7.9% | -7.8% | -6.9% | -6.1% |
| leftover from 0.7 | -4.9% | -5.2% | -5.1% | -4.5% | -3.9% |
| leftover from 0.9 | -2.6% | -2.6% | -2.6% | -2.4% | -2.2% |
| leftover from 0.99 | -1.2% | -1.2% | -1.2% | -1.0% | -0.8% |
| no draft under 0.25 kept | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| no draft under 0.5 kept | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| no draft under 1 kept | +0.0% | -0.0% | -0.1% | -0.2% | -0.2% |
| no draft under 1.5 kept | -1.1% | -1.2% | -1.3% | -0.9% | -1.2% |
| leftover from 0.9, no draft under 0.5 | -2.6% | -2.6% | -2.6% | -2.4% | -2.2% |

### Temperature 0, against the loop with any number of rows

| Arm | At once | Waiting | Design, low | Design, middle | Design, high |
| --- | ---: | ---: | ---: | ---: | ---: |
| loop, size chosen first | +0.0% | +0.2% | +0.1% | +0.0% | -0.0% |
| loop, any number of rows | 6.215 ms | 7.167 ms | 6.619 ms | 7.344 ms | 8.406 ms |
| plain steps | -50.1% | -48.8% | -46.6% | -46.0% | -44.0% |
| cut 0.95 | -0.2% | +0.2% | -0.1% | -0.1% | +0.2% |
| cut 0.9 | -0.4% | -0.0% | -0.0% | -0.2% | -0.1% |
| 1 child | -2.5% | -2.7% | -1.0% | -0.8% | -0.8% |
| 2 children | -0.4% | -0.4% | -0.6% | -0.8% | +0.2% |
| 3 children | -0.0% | +0.1% | +0.0% | -0.1% | -0.0% |
| 6 children | +0.2% | +0.3% | -0.2% | -0.2% | +0.3% |
| RadixArk | -0.1% | -0.1% | +0.2% | -0.1% | -0.3% |
| floor 0.05 | -6.2% | -3.9% | -17.6% | -17.4% | -23.2% |
| floor 0.10 | -1.2% | -0.1% | -6.1% | -6.2% | -10.0% |
| floor 0.15 | -0.7% | -0.5% | -2.7% | -2.9% | -5.1% |
| floor 0.20 | +0.2% | +0.2% | -0.0% | -0.2% | -1.5% |
| floor 0.25 | -0.3% | -0.1% | +0.9% | +0.7% | +0.1% |
| floor 0.30 | -1.7% | -1.4% | +0.3% | +0.3% | +0.2% |
| floor 0.40 | -5.2% | -4.5% | -2.0% | -1.8% | -1.2% |
| leftover always | -10.6% | -11.2% | -10.1% | -9.2% | -8.1% |
| leftover from 0.5 | -8.6% | -9.1% | -8.8% | -8.2% | -7.2% |
| leftover from 0.7 | -5.7% | -6.2% | -6.5% | -5.8% | -5.3% |
| leftover from 0.9 | -3.4% | -3.7% | -3.3% | -3.6% | -3.3% |
| leftover from 0.99 | -1.7% | -1.4% | -1.6% | -1.7% | -1.4% |
| no draft under 0.25 kept | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| no draft under 0.5 kept | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% |
| no draft under 1 kept | -0.1% | +0.0% | -0.0% | -0.1% | +0.0% |
| no draft under 1.5 kept | -0.9% | -1.0% | -0.7% | -0.7% | -0.8% |
| leftover from 0.9, no draft under 0.5 | -3.4% | -3.7% | -3.3% | -3.6% | -3.3% |

### Sampled, sizes, shapes and first guesses

| Arm | Splash's line | Design, low | Design, middle | Design, high |
| --- | ---: | ---: | ---: | ---: |
| 4 children, up to 16 rows | 8.445 ms | 7.262 ms | 8.078 ms | 9.226 ms |
| up to 2 rows | -27.9% | -14.9% | -14.3% | -12.9% |
| up to 3 rows | -13.2% | -5.8% | -5.5% | -4.9% |
| up to 4 rows | -6.2% | -2.8% | -2.7% | -2.2% |
| up to 5 rows | -3.2% | -1.4% | -1.2% | -1.1% |
| up to 6 rows | -1.7% | -0.5% | -0.4% | -0.3% |
| up to 8 rows | -0.1% | +0.2% | +0.4% | +0.1% |
| 1 child | -3.2% | +0.1% | +0.3% | +0.2% |
| 2 children | -0.2% | +0.0% | +0.1% | +0.0% |
| floor 0.15 | -0.9% | -1.8% | -1.8% | -3.6% |
| floor 0.2 | -3.0% | -0.3% | -0.3% | -1.2% |
| floor 0.25 | -5.3% | +0.1% | +0.2% | -0.2% |
| floor 0.3 | -7.4% | +0.1% | +0.3% | +0.4% |
| floor 0.35 | -9.7% | -0.5% | -0.2% | +0.2% |
| floor 0.4 | -11.9% | -1.4% | -1.0% | -0.4% |
| floor 0.5 | -17.5% | -4.9% | -4.3% | -3.2% |
| size chosen first | -0.0% | +0.2% | +0.2% | +0.1% |
| RadixArk | +0.1% | +0.1% | +0.3% | +0.2% |
| switch, trial every 8 | -0.1% | -0.1% | +0.1% | -0.1% |
| switch, trial every 32 | -0.1% | -0.2% | +0.0% | -0.0% |
| block's odds | +2.4% | +1.5% | +1.7% | +1.8% |
| half block | +3.1% | +2.8% | +2.7% | +2.6% |
| ideal 0.1 | +2.9% | +1.9% | +2.0% | +1.8% |
| ideal 0.25 | +6.4% | +5.0% | +5.0% | +4.8% |
| ideal 0.5 | +10.2% | +10.0% | +10.0% | +9.9% |
| ideal 1 | +14.2% | +15.5% | +15.6% | +15.7% |

### Temperature 0, sizes, shapes and first guesses

| Arm | Splash's line | Design, low | Design, middle | Design, high |
| --- | ---: | ---: | ---: | ---: |
| 4 children, up to 16 rows | 7.599 ms | 6.619 ms | 7.344 ms | 8.406 ms |
| up to 2 rows | -33.8% | -20.9% | -20.6% | -19.0% |
| up to 3 rows | -18.6% | -11.1% | -11.0% | -10.0% |
| up to 4 rows | -10.7% | -6.9% | -7.0% | -5.8% |
| up to 5 rows | -4.3% | -3.1% | -3.3% | -2.6% |
| up to 6 rows | -2.2% | -2.0% | -2.2% | -1.5% |
| up to 8 rows | +0.4% | +0.0% | -0.1% | +0.1% |
| 1 child | -5.0% | -1.0% | -0.8% | -0.8% |
| 2 children | -0.1% | -0.6% | -0.8% | +0.2% |
| floor 0.15 | -1.3% | -2.7% | -2.9% | -5.1% |
| floor 0.2 | -2.3% | -0.0% | -0.2% | -1.5% |
| floor 0.25 | -4.5% | +0.9% | +0.7% | +0.1% |
| floor 0.3 | -7.5% | +0.3% | +0.3% | +0.2% |
| floor 0.35 | -10.1% | -0.4% | -0.3% | -0.0% |
| floor 0.4 | -13.2% | -2.0% | -1.8% | -1.2% |
| floor 0.5 | -18.1% | -4.9% | -4.6% | -3.5% |
| size chosen first | +0.0% | +0.1% | +0.0% | -0.0% |
| RadixArk | +0.1% | +0.2% | -0.1% | -0.3% |
| switch, trial every 8 | +0.3% | +0.3% | -0.2% | -0.4% |
| switch, trial every 32 | -0.0% | +0.2% | -0.0% | -0.3% |
| block's odds | +2.9% | +3.0% | +2.6% | +2.6% |
| half block | +3.7% | +3.3% | +3.1% | +3.1% |
| ideal 0.1 | +5.7% | +3.7% | +3.4% | +2.5% |
| ideal 0.25 | +8.1% | +9.6% | +9.5% | +7.9% |
| ideal 0.5 | +11.3% | +15.3% | +14.9% | +14.9% |
| ideal 1 | +15.1% | +17.4% | +17.3% | +16.6% |
