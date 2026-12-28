# The Qwen4 forms that are still off: one run on the Mac mini

Thread "Join the faster Qwen4 engine forms". Code: branch `claude/project-thread-ncf72y`, whose folder `.mac-turn/` holds these scripts. It stands on PR 253. Every form is off by default. Journal entry QWEN4-96.

| Part | What it times | Minutes (*estimate*) |
| --- | --- | ---: |
| `build` | Builds, without the GPU, before the turn | |
| `tests` | The device tests of the forms | 2 |
| `blocks` | Issue 258: four ways to choose the token blocks (exact, near, sifted, sifted with products of 4 rows) at 8,000, 32,000, 97,000 and 129,000 tokens, 1, 2, 4 and 8 rows, with the scores, the choice and the attention apart, and the blocks that rows share | 4 |
| `prime` | 64 experts prepared after a prompt of 99,000 tokens, against none, each in a new process | 3 |
| `passes` | Short recurrent step at 1, 4 and 16 rows, wide expert tiles at 16, three texts | 2 |

If time is short, leave out `passes`, then `prime`. A refused process runs once more, which adds its minutes. The loan of the image model's room is arm `i` of "Build the Qwen4 expert store". #123 is closed.

## Rules, fixed before the run

- **Every form:** only intervals that `steady.py` accepts count. Swap may grow by 2 MB at most in the whole run, and the footprint stays under 20.03 GB.
- **Blocks:** in each cell of length and rows the fastest way wins, if both quarters of its difference from today's way are on its side. `scoring_for` gets limits only between measured cells, at the longer one. All ways choose the same blocks, which the tests check, so no fidelity gate is needed. Two rows of a pass get a ticket for one joined list only if they share more than half of their blocks and the attention alone takes more than 1 ms at 8 rows.
- **Prepared experts:** one pair of processes only shows the size. The default stays at 64 unless the steps read more experts or take longer with it. Then it is timed again before any change.
- **Short recurrent step:** on if it takes less time than `usual` at 4 rows in all three texts, by more than `again` differs from `usual`, and loses at no other number of rows by more than that.
- **Wide tiles:** on if `wide tiles` takes less time than `same experts` at 16 rows in all three texts, by more than `again` differs. They round in another way, so a win also needs the fidelity gate at 16 rows before it goes into main.

## On the Mac

```sh
cd ~/lwie-joined && git fetch origin claude/project-thread-ncf72y && git checkout --detach FETCH_HEAD
tools=~/lwie-joined-results/open-forms-tools && mkdir -p $tools/benchmarks && cp .mac-turn/* $tools/ && cp -R benchmarks/tools $tools/benchmarks/
export OUT=~/lwie-joined-results/open-forms STEADY=$tools
cd modules/apple-m5-pro/qwen4/compute
bash $tools/turn.sh build # before the turn
bash $tools/turn.sh tests && for part in blocks prime passes; do bash $tools/turn.sh $part; done
```

Afterwards remove `target` in the compute folder and tell the coordinator that the Mac is free.
