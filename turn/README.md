# Issue 144, step 2: does the model's own block hide beside the draft?

**10 minutes alone on the Mac, on the steady testbed.** The rule below was written on 2026-12-28, before any run on the Mac.

```sh
git fetch origin claude/project-thread-1z136i
git worktree add --detach ~/lwie-block-beside FETCH_HEAD
python3 ~/lwie-block-beside/turn/turn.py build   # when nobody measures
python3 ~/lwie-block-beside/turn/turn.py run     # alone
```

`run` ends with the table and one line that starts with `ANSWER`. Results stay in `~/lwie-block-beside-results`.

## What it times

A stand-in with the shapes of the model's prediction block: an attention block of the trunk with one more product and mix. Each pass runs nine commands: the draft alone (twice), the block alone, and both together in six places. The draft has the two forms that `main` uses: its list when sampling, Splash's ranges at temperature 0. Four texts, 60 passes each, at 1, 2, 3 and 5 rows. The memory is that of a load by the module.

The figure is **what the command with both takes more than the draft alone**, at 2.70 rows sampled and 3.10 at temperature 0, on the line between the timed rows. The block runs a row for each token of the cycle, and these are the tokens of a cycle in the replay. Texts 0 and 1 choose the best place and texts 2 and 3 give its figure. The host's score of the draft's 16 candidates is not in the stand-in and counts 0.04 ms, the time of the draft's links in `draft.md`.

## The rule

| ms a cycle | Sampled | Temperature 0 |
| --- | ---: | ---: |
| Cycle, modeled for `main` | 17.03 | 18.22 |
| Speed that the block gives before its cost | +3.3% (2.5 to 4.1) | +3.4% (1.8 to 5.0) |
| That is worth | 0.57 (0.43 to 0.70) | 0.61 (0.33 to 0.91) |
| Memory: 348 expert slots, estimated | 0.14 to 0.26 | 0.14 to 0.26 |
| 1% that has to be left | 0.17 | 0.18 |
| **The block may add at most** | **0.20** | **0.23** |

- **Sampled at most 0.20: build it**, for temperature 0 as well if that figure is at most 0.23. The measured gain of the built form then decides whether it goes in.
- **Sampled above 0.20, temperature 0 at most 0.23: build it for temperature 0 only.**
- **Both above: close issue 144** with the figures. Up to about 0.37 ms the model would still leave a gain under 1%. The replay does not resolve that, and the block takes 594 MB from the experts.
- **No answer:** the draft differs from itself by more than 0.05 ms, or a text is refused twice.

## Where the cycle comes from

It is modeled, not timed. The base is the paired run at beedbd15 ([costs-paired.json](../benchmarks/replay/costs-paired.json) up to 8 rows). Two gains measured since then come off: the head in two parts, 0.28 to 0.41 ms by rows, and the draft's list when sampling, 0.47 ms. Between 4 and 8 rows the head's gain is on a line. The replay of `main` then gives the gains above over 256 replays of four texts of each kind. At temperature 0 the gain was +4.3% to +4.6% before: `main`'s loop does better without the block now, and no better with it.

The program also prints the time of the pass at each number of rows. If those times are more than 1 ms from the passes that this table supposes, model the limit again before you trust an answer near it.

## Checks

The trial in the Mac emulator passed with every place and both forms of the draft: the guesses and the text stay the same bit by bit. It passed in the normal order and with the dispatches between two waits reversed, which shows a missing wait. `trial.rs` is that check. The emulator says nothing about time.
