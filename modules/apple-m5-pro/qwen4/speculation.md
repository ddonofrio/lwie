# The speculation loop

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Investigations [QWEN4-42](../../../.agents/investigations/qwen4-42.md), [QWEN4-53](../../../.agents/investigations/qwen4-53.md) and [QWEN4-54](../../../.agents/investigations/qwen4-54.md) · [What each draft costs](prediction-block.md) · [Tests](compute/DEVELOPMENT.md)

A cycle checks several guesses of the draft in one pass of the target and keeps those that agree. [The host's part](compute/src/speculation.rs) decides which guesses get a row, which ones stay and how large the next pass is. It runs on every machine. [The device's part](compute/src/speculation/device.rs) joins it to the engine and the draft and needs Apple silicon. **It passes the fidelity gate.** In alternating runs on the Mac mini it generated 33% to 50% faster than Splash, a provisional figure. [The report](../../../benchmarks/results/qwen4-speculation/README.md) has the figures, taken on a tree with every open piece of the engine. Where a figure below comes from a replay, the text says so.

## A cycle

| Step | Call | What it reads |
| --- | --- | --- |
| Find the guesses that the text itself gives, while the draft runs | `read` | The prompt and the reply so far |
| Choose the size of the pass, before the draft has ended | `size` | Finished cycles and the copied guesses |
| Grow the tree and pick its rows | `grow` | The draft's candidates and scores, the tokens still wanted, the stop tokens |
| Test the guesses and draw the token after them | `accept` | The target's odds for the rows on the path |
| Learn from the cycle | `finish` | The tree, what stayed and the time |

The rows come in the order in which they were chosen, and a row always comes after the one it follows. `Tree::parents` is the list that the attention and the recurrent step take.

[A generation](compute/src/speculation/cycle.rs) joins these calls with the device, which it reaches through the trait `Engine`. It starts the draft of the next cycle before it gives the caller the tokens of the last one, so the device works while the caller sends them. The next pass is encoded while the draft runs. At the end of a reply only the kept rows are committed. The tests use small models in place of the device.

[`Joined`](compute/src/speculation/device.rs) is that trait over the real engine and any `Guesser`. `DFlash` is the draft and `Nothing` gives plain steps. One command commits the kept rows and runs the draft. The draft reads rows of the pass that has ended and the commit writes keys and values, so the two run side by side. The engine encodes a pass when its rows are known and can send it to the device in parts, so `prepare` does nothing. `read_prompt` takes all but the last token of a prompt through [the prompt pass](prompt-pass.md), adds the captured rows of the last 2,048 to the draft's window, and gives the best tokens after a plain step of the last one. Checks for equal bits read a prompt by plain steps instead, because the pass has only the kernels of the matrix units.

The draft shares the output head with the engine, which splits it into [two parts](head.md#skipping-tokens). The engine has to be loaded before the first run of the draft.

## The text follows the target

- **Children are drawn, then tested.** A row draws up to four different candidates from the draft's odds. The target keeps each one with probability min(1, p/q), in the order drawn. After a refusal the target keeps max(p - q, 0), and the draft loses that candidate. The row that keeps none draws from what is left. At temperature 0 the children are the best candidates, and the same rule keeps the target's first choice.
- **A child without a row is tested too.** If it stays, it ends the cycle and the next one starts from it.
- **A row never depends on the draws of its own children.** A guess gets its place in the tree before it draws. The choice may read its own token, the guesses before it and other branches. [Issue #90](https://github.com/ddonofrio/lwie/issues/90) allows it to read "the drawn candidates", which is too wide. Suppose that a guess gets a row only when its own first child is a certain token. The cycles with a row then favor that token, those without one draw freely, and the text no longer follows the target. [A test](compute/tests/speculation.rs) shows it.
- **No random number serves two choices**, because the draws of one branch can decide a row of another.

The tests enumerate every draw of a small target and draft. The odds of each text equal the target's within 1e-12, for several floors, sizes and shapes, and also while the loop learns from its cycles.

## Guesses copied from the text

Where the last tokens of a request occurred earlier in it, the tokens that followed them there are guesses too. They cost no draft run. `Shape::lookup` is the shortest match that is copied, 3 tokens or more. **The service uses 3 by default**, because an edit of a long file came 38% faster with it ([QWEN4-53](../../../.agents/investigations/qwen4-53.md#on-the-mac-mini)). In the loop itself it is off by default.

[The index](compute/src/speculation/lookup.rs) gives the longest run of last tokens that also ends earlier, compared up to 64 tokens, and the most recent place among equals. The rule and the structure are Splash's ([`LookupProposals.hpp`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/LookupProposals.hpp#L18-L38)). It takes about 0.1 µs a token on the cloud machine, and by its arithmetic at most 76 bytes a token, 10 MB for 131,072. The first cycle reads the whole prompt.

- **The copied token is the first child of its row**, and the target tests it first. This is the test above with a proposal of odds 1: the target keeps the token with its own odds of it, and after a refusal both sides lose it. The row draws its other children from the draft's odds without that token, so no guess is tested twice.
- **The text stays exact.** The copied token comes from the text and not from a draw, so it is fixed before anything is drawn after its row. A row may depend on it. The tests go over every draw, with copied tokens that are candidates of the draft and others that are not.
- **It costs no time to test one.** With one drawn child, the chance that the row keeps some guess is never lower with the copied token than without it. With two or three it was lower in under 1% of 70,000 random pairs of odds, by at most 0.033, and higher by 0.10 to 0.13 on average. Only a row costs time, and a copied guess gets one by its own chance.
- **Copies wait until the text repeats.** Every copy is tried against the text as it grows, whether it was a guess or not. Copies are guesses while the last trials were right for 4 tokens in a row on average (`Shape::trust`), or after a match of 16 tokens. A trial costs a comparison and no row. So a reply that does not repeat makes the same passes as without copies.
- **Up to 15 tokens are copied**, past the draft's seven levels. After a copied token that is no candidate the draft has no odds, so that row has its copied child only.

[The chance of a copied token](compute/src/speculation/copies.rs) starts from Splash's table, by the length of the match, the place of the token and what the draft thinks of it. The table is a fit on two other models at temperature 0, and every tested token corrects it. Sampled replies that repeat little keep fewer copies than it says, so a second table has their shares. It serves only when copies are guesses from the start, because the switch leaves the replies that repeat. The learned constants of the draft's guesses do not see copied ones.

These points differ from Splash. The Mac mini has timed them only together.

| Point | Splash | Here |
| --- | --- | --- |
| The copied token among the draws | The draft can draw it too, and it then joins that row | The draft draws from the others |
| A match that reaches the end of the text | Copies up to the last token ([`LookupProposals.hpp`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/LookupProposals.hpp#L62-L65)) | Goes on over the copied tokens, as a repeated pattern does |
| Size of the pass | See the table below | The copied guesses alone can ask for a larger pass, because they are known before the draft |
| When copies are guesses | After every match of 3 tokens or more | Once the text repeats |
| Learning | Kept over the session, apart for greedy and sampled lanes | The caller can carry `Generation::copies` to the next reply of the same kind. A repeatable reply always starts afresh |

## Which guesses get a row

A row adds one token if every guess up to it stays. Its chance is the product of the chances along its path. The chance of a guess is a logistic function of the draft's odds, with one constant for each level, and is at most what the guesses before it left. At temperature 0 the start values are Splash's for two other models ([`VerifyBudget.hpp`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/VerifyBudget.hpp#L46-L53)). They are corrected after every cycle.

When sampling, a guess is drawn first and then kept with min(1, p / q). So the first child of a row stays more often than its odds say, and a later one is tested only after every child before it was refused. The chance is therefore that of the guess's own test, from its odds among the candidates left to draw, with one slope for the first child, another for the later ones, and a constant for each place. The start values are fitted on four recorded sampled replies of this model. By the model of issue #121, this takes about 5% less time per token on those texts. That is not measured on the Mac. `Shape::by_place` turns it off.

When sampling, the draft's scores are multiplied by 0.75 before they become odds, which makes the odds flatter. The same odds draw a guess and test it, so the text still follows the target. By the replay of issue #140, this gives 0.8% more speed (0.5% to 1.1%), and the Mac [does not resolve it](../../../benchmarks/results/qwen4-speculation/README.md#which-choices-win). A temperature below 1 takes the factor in part, `1 - 0.25 × temperature`, which no record tests. `Shape::flat` holds the factor.

A row is checked when its chance is at least the time that this row adds to the pass, multiplied by 0.9 of the recent tokens per millisecond. The share of 0.9 is the best in the replay of issue #121. The time comes from the table of measured cycles in `Costs::MEASURED`, multiplied by one factor fitted to the recent cycles. The tree ends at the first row that does not pay, so no choice depends on the draws of later rows. By the replay of issue #121, the table gives 1.2% more speed than a straight line when sampling and 1.9% more at temperature 0. That is not measured on the Mac. The rule is Splash's for experts that stream from the SSD ([`models.md`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/models.md?plain=1#L1297-L1312)).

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

## Commands before their turn

Between two commands the device waits for the host: for its hearing of the end, its work, and the commit. `Joined::ahead` takes the commit and the hearing out. **It is off by default until a measurement supports it.**

- **[A gate](compute/src/handoff.rs) starts each command.** Its kernel polls a cell in shared memory until the host opens it. It then copies the words that the host left, which say what the command is for. After about a quarter of a second it gives up and copies words for an idle run in their place. The kernel alone decides, so a late host changes nothing.
- **A bell ends each command.** Its kernel copies the results and stores a number that the host polls. The host sleeps for most of the usual time first.

| While this runs | The host prepares |
| --- | --- |
| The draft | The pass, encoded with all the rows of its size. It commits the pass once the draft has passed its gate, and opens it when it has the tree |
| The pass | The next draft, committed behind its gate. The kept rows and the known token open it |

- **A pass has all the rows of its size**, because it is encoded before the tree. Unused ones repeat the first row, and nothing keeps them. The loop therefore counts the cost of a row over the size, and a size has to be worth all of its rows (`Pace::whole`). `Joined::whole` makes the same choices without the gates, so that the two can be compared with the same trees.
- **A gate that gave up changes no token.** The pass is not committed before the draft has passed its gate, so the rows that the draft commits are still there, and both commands run again. A lost pass runs again with all the rows of its size, because the number of rows picks the kernels and their rounding. The experts that it asked for behind a closed gate are neither read nor counted.
- **A session is refused after an error that could lose kept rows.** That is one between the choice of the kept rows and the command that brings them to the device.
- **Nothing polls while the caller has the tokens.** Then the draft runs, and the pass after it is encoded but not committed.
- **Every way out opens the gates**: the last token, a stop token, an error, `end` and dropping `Joined`. The session keeps the rows that the loop kept.
- **The device decides at the start whether this works.** `Kernels::new` runs a gate that the host opens late, and reads plain host writes behind it. Without an answer, `ahead` returns `Unsupported`, and the caller uses the loop as it was.

## Repeat a reply

The time of a cycle changes between runs, and it decides rows, which decide what is drawn. A request whose client chose a seed sets `repeatable`. The loop takes the two apart: a request without a seed draws a fresh one, which only starts the random numbers. The floor of a repeatable request stays at the start values and no choice reads the clock. The chances of the guesses start from their start values in every request and learn from its own cycles, so nothing comes from earlier requests, and a pass that the engine gives up runs the same tree again. This costs speed when those values are not right, so other requests do not use it. On the four texts of the baseline [no cost shows](../../../benchmarks/results/qwen4-speculation/README.md#which-choices-win). Two processes gave the same 1,024 tokens for each text.

## Cost on the host

On the cloud machine, a tree of 16 nodes with four children each takes 12 µs, the test 1 µs and the learning 1 µs. A launch cycle of Splash takes about 22 ms. The time on the Mac is not measured.
