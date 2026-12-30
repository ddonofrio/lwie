# Replay the speculation loop on recorded texts

The way a cycle guesses is host logic, so records can score it without the device. The replay runs [the loop's own code](../modules/apple-m5-pro/qwen4/speculation.md) over a recorded text and takes the time of each pass from a table. The investigation is [QWEN4-52](../.agents/investigations/qwen4-52.md), from [issue #121](https://github.com/ddonofrio/lwie/issues/121), and [the answers](../modules/apple-m5-pro/qwen4/guessing.md) are a note of the module.

**Its times are modeled.** They are sums of kernels measured alone, and no pass of LWIE has confirmed them. Compare arms with it. Do not report a speed from it.

## How a text is replayed

A cycle draws guesses at random and tests them at random. A recorded text is one result of such draws. The replay grows the loop's tree and [draws again, only among the outcomes that give the recorded text](../modules/apple-m5-pro/qwen4/compute/src/speculation/replay.rs). The cycles are then distributed as those of a request that wrote this text. [A test](../modules/apple-m5-pro/qwen4/compute/tests/replay.rs) lets a small model write texts with the loop, replays them and compares the cycles.

The tree, the test of the guesses, the learned chances, the choice of rows and the copied guesses are the engine's functions. Only the draft, the target and the clock are replaced.

- **The recorded odds must be the ones that the text was sampled from**, after the sampler's cuts. With odds from another engine or form, the cycles are those of a slightly different request. The texts here and their odds both come from Splash, but from two runs, so rounding differs between them. Where the odds do not list the text's token, `replay_record.py` gives it all of them and counts it as `outside` in `record.json`. That count should be near zero. In a finished record, a sampled token with a share under one in a million is an error.
- **Off the text** the record has no odds of the target. The replay needs none, because the loop never goes on from a refused guess.
- **The draft** is known at every start, with the scores of its 16 candidates after each of the 16 before them. So a guess after a refused candidate has its true odds.
- **Limits.** The texts are four sampled and four greedy replies of 1,024 tokens, all of them reasoning. The table charges the same for every pass of a size, so a pass that misses more experts than another is not seen.

## Make a record

1. Record the texts, the target's odds and the draft as in [the draft protocol](qwen4-drafts.md). The captures of the target's rows are needed again in the next step.
2. Write the draft's scores after every candidate. This takes the processor about two and a half minutes for four texts.

   ```sh
   python benchmarks/draft_lattices.py MODEL-00001-of-00002.gguf DFLASH2 TEXTS CAPTURES DRAFT_RECORD LATTICE
   ```

3. Pack all of it. Leave out `--target` for replies generated at temperature 0, and `--block` without a record of the model's own block.

   ```sh
   python benchmarks/replay_record.py TEXTS RECORD --target TARGET --draft incoai=LATTICE radixark=LATTICE_2 --block BLOCK
   ```

`record.json` lists the texts. Each text has these little-endian files, one row for each start:

| File | A row |
| --- | --- |
| `NAME.tokens.u32` | One token of the prompt and the reply |
| `NAME.target.ids.u32`, `NAME.target.odds.f32` | The target's 20 best tokens after a prefix, and their odds under the request's cuts |
| `NAME.DRAFT.ids.u32` | 7 levels of 16 candidates, in the order of the draft's own scores |
| `NAME.DRAFT.scores.u16` | 7 × 16 × 16 distances from the best score, in steps of 1/1024: level, candidate before, candidate |
| `NAME.block.ids.u32`, `NAME.block.scores.f32` | The 20 best first guesses of the model's own block |

## Score

```sh
cd modules/apple-m5-pro/qwen4/compute
cargo run --release --locked --example replay -- RECORD COSTS.json ARMS.json 64 > replay.jsonl
python ../../../../benchmarks/replay_report.py replay.jsonl
```

The last argument is the number of replays of each text. The report compares every arm with the first one. Its interval resamples blocks of 128 tokens, so it covers these texts and not other kinds of text. Differences under about 0.3% need more replays.

The folder `replay/` holds the cost tables, such as [the middle one](replay/costs-design-middle.json), and the arms of the note, such as [its questions](replay/arms-questions.json). A cost table has the milliseconds of a `pass` by its rows, of a run of the `draft` and of the `rest` of a cycle. Sizes that are missing lie on a line between their neighbours, and 1 and 16 rows are required. `alone` and `beside` are lists for the rows after the first: what a row without a sibling before it, or with one, takes more than the pass says ([why](../modules/apple-m5-pro/qwen4/row-price.md)). An arm has these fields:

| Field | Meaning |
| --- | --- |
| `name` | Its title in the report |
| `draft` | The draft of the record, or a list of two to switch between |
| `children`, `levels`, `most`, `cut` | Children of a row, depth of the draft, most rows, and the top_p of the draft's odds. By default 4, 7, 16 and 1 |
| `rows` | `"sized"` chooses the size before the draft and is the default. `"free"` takes every row that pays. A number is a fixed floor on a row's chance, and a list is one floor for each row |
| `leftover` | Use the guesses that the last run of the draft left, from this chance on |
| `poor` | No draft while the recent cycles kept fewer guesses than this |
| `flat` | What the draft's scores are multiplied by at temperature 1. 1 by default here, 0.75 in the loop |
| `product` | Exponents of the draft's and the block's odds in the first guess, and the score of a candidate that the block does not list |
| `unsure` | Uses `product` only where the draft's best first guess has less than these odds |
| `block`, `ideal` | The share of the block's odds, or of the target's own, in the first guess. No draft can know the target's odds, so `ideal` is a bound |
| `trial` | Cycles between two trials of the draft that is not in use |
| `more` | Milliseconds more for a run of the draft |
| `lookup`, `carry` | The shortest match that is copied, and whether the counts of the texts before go on |
| `beside` | A list like that of `rows`: how much lower the floor of a row is if a sibling stands before it |
| `row`, `rate` | One cost for every row in place of the times of COSTS, and the first tokens per millisecond. Both matter only for `"sized"` and `"free"`, which price the rows as the loop does |

The tables of the note written before 25 December 2026 compare with a loop that had one cost for every row. To repeat them, give the first arm a `row` of a seventh of the time from 1 to 8 rows, 1.37 with [the measured table](replay/costs-measured.json).

## Fit other odds

[`guess_odds.py`](guess_odds.py) counts, for each level, the target's odds that lie on the 16 candidates and the share that one guess keeps. It then fits odds from the draft's scores and other sources on all texts but one and scores them on that one:

```sh
python benchmarks/guess_odds.py RECORD --sources temperature text block
```

It judges one guess and not a tree. What it finds best can lose in the replay ([example](../modules/apple-m5-pro/qwen4/guessing.md#better-odds-for-the-guesses)).

## Score cheaper forms of the model's own block

A form runs fewer experts, keeps fewer of them in memory, or lets its attention see fewer rows. [`forms-block.json`](replay/forms-block.json) lists those of [QWEN4-92](../.agents/investigations/qwen4-92.md), and the head of [the program](../modules/apple-m5-pro/qwen4/compute/examples/second_opinion.rs) explains the fields. It needs the model and no device. It runs the trunk once for each text, about 25 tokens a second on the Mac mini, and then each form in seconds:

```sh
cargo run --release --example second_opinion -- MODEL TEXTS LATTICES FORMS.json OUT
python ../../../../benchmarks/second_opinion.py RECORD OUT --write FOLDER
```

LATTICES is what `draft_lattices.py` wrote. The report has the points that each form adds to the first guess on the text left out, its weights, and how the gain spreads over how sure the draft is. `--write` makes a record for the replay from each form.

## Checks

- With [passes that cost nothing more](replay/costs-free-rows.json) and [fixed shapes](replay/arms-fixed-shapes.json) it gives the tokens per pass of [drafts.py](drafts.py). The note has both.
- **Not done yet:** the tokens and rows per cycle of the loop on the Mac, on the same prompts. Until they agree, a score is a reason to measure and nothing more.
