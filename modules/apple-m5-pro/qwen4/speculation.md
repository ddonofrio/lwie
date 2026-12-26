# The speculation loop

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Investigation [QWEN4-42](../../../.agents/investigations/qwen4-42.md) · [What each draft costs](prediction-block.md) · [Tests](compute/DEVELOPMENT.md)

A cycle checks several guesses of the draft in one pass of the target and keeps those that agree. [The host's part](compute/src/speculation.rs) decides which guesses get a row, which ones stay and how large the next pass is. It runs on every machine. [The device's part](compute/src/speculation/device.rs) joins it to the engine and the draft and needs Apple silicon. **It passes the fidelity gate.** In alternating runs on the Mac mini it generated 33% to 50% faster than Splash, a provisional figure. [The report](../../../benchmarks/results/qwen4-speculation/README.md) has the figures, taken on a tree with every open piece of the engine. Where a figure below comes from a replay, the text says so.

## A cycle

| Step | Call | What it reads |
| --- | --- | --- |
| Choose the size of the pass, before the draft runs | `size` | Finished cycles |
| Grow the tree and pick its rows | `grow` | The draft's candidates and scores, the tokens still wanted, the stop tokens |
| Test the guesses and draw the token after them | `accept` | The target's odds for the rows on the path |
| Learn from the cycle | `finish` | The tree, what stayed and the time |

The rows come in the order in which they were chosen, and a row always comes after the one it follows. `Tree::parents` is the list that the attention and the recurrent step take.

[A generation](compute/src/speculation/cycle.rs) joins these calls with the device, which it reaches through the trait `Engine`. It starts the draft of the next cycle before it gives the caller the tokens of the last one, so the device works while the caller sends them. The next pass is encoded while the draft runs. At the end of a reply only the kept rows are committed. The tests use small models in place of the device.

[`Joined`](compute/src/speculation/device.rs) is that trait over the real engine and any `Guesser`. `DFlash` is the draft and `Nothing` gives plain steps. One command commits the kept rows and runs the draft. The draft reads rows of the pass that has ended and the commit writes keys and values, so the two run side by side. The engine encodes a pass when its rows are known and can send it to the device in parts, so `prepare` does nothing. `read_prompt` reads a prompt by plain steps, which is slow and only good enough for these measurements.

The draft shares the output head with the engine, which stores it in the order of the dense products. The engine has to be loaded before the first run of the draft.

## The text follows the target

- **Children are drawn, then tested.** A row draws up to four different candidates from the draft's odds. The target keeps each one with probability min(1, p/q), in the order drawn. After a refusal the target keeps max(p - q, 0), and the draft loses that candidate. The row that keeps none draws from what is left. At temperature 0 the children are the best candidates, and the same rule keeps the target's first choice.
- **A child without a row is tested too.** If it stays, it ends the cycle and the next one starts from it.
- **A row never depends on the draws of its own children.** A guess gets its place in the tree before it draws. The choice may read its own token, the guesses before it and other branches. [Issue #90](https://github.com/ddonofrio/lwie/issues/90) allows it to read "the drawn candidates", which is too wide. Suppose that a guess gets a row only when its own first child is a certain token. The cycles with a row then favor that token, those without one draw freely, and the text no longer follows the target. [A test](compute/tests/speculation.rs) shows it.
- **No random number serves two choices**, because the draws of one branch can decide a row of another.

The tests enumerate every draw of a small target and draft. The odds of each text equal the target's within 1e-12, for several floors, sizes and shapes, and also while the loop learns from its cycles.

## Which guesses get a row

A row adds one token if every guess up to it stays. Its chance is the product of the chances along its path. The chance of a guess is a logistic function of the draft's odds, with one constant for each level, and is at most what the guesses before it left. At temperature 0 the start values are Splash's for two other models ([`VerifyBudget.hpp`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/VerifyBudget.hpp#L46-L53)). They are corrected after every cycle.

When sampling, a guess is drawn first and then kept with min(1, p / q). So the first child of a row stays more often than its odds say, and a later one is tested only after every child before it was refused. The chance is therefore that of the guess's own test, from its odds among the candidates left to draw, with one slope for the first child, another for the later ones, and a constant for each place. The start values are fitted on four recorded sampled replies of this model. By the model of issue #121, this takes about 5% less time per token on those texts. That is not measured on the Mac. `Shape::by_place` turns it off.

When sampling, the draft's scores are multiplied by 0.75 before they become odds, which makes the odds flatter. The same odds draw a guess and test it, so the text still follows the target. By the replay of issue #140, this gives 0.8% more speed (0.5% to 1.1%), and the Mac [does not resolve it](../../../benchmarks/results/qwen4-speculation/README.md#which-choices-win). A temperature below 1 takes the factor in part, `1 - 0.25 × temperature`, which no record tests. `Shape::flat` holds the factor.

A row is checked when its chance is at least the time that this row adds to the pass, multiplied by 0.9 of the recent tokens per millisecond. The share of 0.9 is the best in the replay of issue #121. The time comes from the table of measured cycles in `Costs::MEASURED`, multiplied by one factor fitted to the recent cycles. The tree ends at the first row that does not pay, so no choice depends on the draws of later rows. By the replay of issue #121, the table gives 1.2% more speed than a straight line when sampling and 1.9% more at temperature 0. That is not measured on the Mac. In a longer text each further row costs more, because it also chooses its blocks: `Costs::at` adds that by the length of the text at the start of the reply (issue #189, provisional figures). The fitted factor may rise until the rows after the first would take the whole cycle. By the replay, both together give 2.7% more speed at 97,000 tokens when sampling and 0.3% at 8,000. The replay's texts are short, so this waits for the Mac. The rule is Splash's for experts that stream from the SSD ([`models.md`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/models.md?plain=1#L1297-L1312)).

These points differ from Splash. No run has measured one of them by itself.

| Point | Splash | Here |
| --- | --- | --- |
| Children of a row | A later child never has a higher chance than an earlier one, so the first ones get the rows ([`sampling.metal`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/decode/sampling.metal#L1570-L1582)) | Each child has its own chance, because every child is tested in any case |
| A stop token, when sampling | Can get a row | Gets none, because no token is wanted after it |
| The time of a row | The slope of a line, the same for every row | Its own step in a table, because the ninth row adds 1.8 ms and the seventh 0.8 ms |
| Size of the pass | The class that holds the chances of the last tree above the floor | The size whose rows gave the most over the recent cycles, less what that size costs by itself |
| Cycles that only keep the line honest | Every 32nd | Every 32nd, and only if the recent cycles had almost equal rows |
| The chance of a drawn guess, when sampling | From the draft's odds before any draw | From its place among the children and the odds left to draw |
| Learning the chances | A fit every 64 cycles | A small step after every guess |

The time of a cycle leaves out the time in which the caller has the tokens, so a slow reader does not make rows look expensive.

`Costs` holds the table, the first rate and an extra cost for each size of pass. It also says how much more or less a row costs with and without a sibling before it: a second child of a row brings 16% to 37% fewer new experts than a deeper row at the same place (counted for issue #138). The modeled gain is 0.2% to 0.4% when sampling, and it is not measured. The table has the median cycle for each number of rows in [the comparison with Splash](../../../benchmarks/results/qwen4-speculation/README.md#a-cycle), with the experts that it missed. By the replay it gives 0.6% more speed than the times of passes alone when sampling, and 1.3% more at temperature 0. That is modeled, and less than the Mac resolves. Above eight rows it rests on a few cycles each. The first rate comes from the replay too.

## Repeat a reply

The time of a cycle changes between runs, and it decides rows, which decide what is drawn. A request whose client chose a seed sets `repeatable`. The loop takes the two apart: a request without a seed draws a fresh one, which only starts the random numbers. The floor of a repeatable request stays at the start values and no choice reads the clock. The chances of the guesses start from their start values in every request and learn from its own cycles, so nothing comes from earlier requests, and a pass that the engine gives up runs the same tree again. This costs speed when those values are not right, so other requests do not use it. On the four texts of the baseline [no cost shows](../../../benchmarks/results/qwen4-speculation/README.md#which-choices-win). Two processes gave the same 1,024 tokens for each text.

## Cost on the host

On the cloud machine, a tree of 16 nodes with four children each takes 12 µs, the test 1 µs and the learning 1 µs. A launch cycle of Splash takes about 22 ms. The time on the Mac is not measured.
