# Cheap forms of the Qwen4 prediction block as a second opinion

[Issue #144](https://github.com/ddonofrio/lwie/issues/144) asks whether the model's own block pays for a second opinion on the first guess of each cycle. **When sampling, no form leaves 1% of speed with the time that the issue assumes for its run.** At temperature 0 the whole block is modeled between 0.8% and 1.5% faster.

Points and routes are counted on the scalar reference. **Speeds and milliseconds are modeled, not measured.** Each kind of text has four replies of 1,024 tokens. The joined odds take weights fitted on the texts of other prompts. The draft alone keeps 70.6% of its first guesses when sampling and 68.4% at temperature 0. Speeds come from the [replay](../../qwen4-replay.md) with the [cycles of the paired run](../../replay/costs-paired.json).

- **Points** are more first guesses kept, in percentage points.
- **Memory** is what the slots taken from the expert store cost, at 0.0004 to 0.00075 ms a cycle for each. That is an estimate from counted reads.
- **Left** is the time that a run of the block may add to a cycle and still leave 1% of speed.
- **Names.** `thin` runs one row a cycle. `present-N` holds only the N most used experts: `drop` leaves a missing one out, `next` takes the best one held and `hold` leaves it out without more weight for the others. `experts-N` routes N experts. `window-N` sees N rows of the past. `coarse` stores the experts in Q4_K.

| Form | Slots | Points, sampled | At 0 | Speed before cost, sampled | At 0 | Break-even ms, sampled | At 0 | Memory, ms | Left ms, sampled | At 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `whole` | 348 | +5.10 | +8.96 | +3.4% | +4.3% | 0.62 | 0.82 | 0.14 to 0.26 | 0.17 to 0.29 | 0.36 to 0.48 |
| `thin` | 348 | +3.11 | +8.04 | +2.3% | +2.8% | 0.41 | 0.53 | 0.14 to 0.26 | -0.03 to 0.09 | 0.07 to 0.20 |
| `experts-0` | 24 | +0.90 | +6.40 | +0.3% | +1.0% | 0.06 | 0.19 | 0.01 to 0.02 | -0.14 to -0.13 | -0.02 to -0.01 |
| `present-64-drop` | 105 | +2.76 | +7.32 | +1.5% | +3.1% | 0.28 | 0.58 | 0.04 to 0.08 | 0.02 to 0.05 | 0.31 to 0.34 |
| `present-64-next` | 105 | +2.94 | +7.47 | +1.8% | +2.3% | 0.32 | 0.43 | 0.04 to 0.08 | 0.06 to 0.10 | 0.16 to 0.19 |
| `present-32-drop` | 64 | +1.87 | +6.94 | +1.0% | +1.8% | 0.18 | 0.35 | 0.03 to 0.05 | -0.05 to -0.03 | 0.11 to 0.13 |
| `present-32-next` | 64 | +2.07 | +7.21 | +1.1% | +2.2% | 0.20 | 0.41 | 0.03 to 0.05 | -0.03 to -0.01 | 0.17 to 0.19 |
| `present-16-drop` | 44 | +1.36 | +6.60 | +0.8% | +2.1% | 0.15 | 0.39 | 0.02 to 0.03 | -0.07 to -0.05 | 0.17 to 0.18 |
| `present-16-next` | 44 | +1.56 | +6.86 | +0.8% | +1.4% | 0.14 | 0.27 | 0.02 to 0.03 | -0.08 to -0.06 | 0.05 to 0.06 |
| `thin-present-128-drop` | 186 | +2.86 | +7.74 | +2.1% | +1.8% | 0.38 | 0.35 | 0.07 to 0.14 | 0.06 to 0.12 | 0.01 to 0.08 |
| `thin-present-128-next` | 186 | +2.89 | +7.80 | +2.1% | +2.4% | 0.37 | 0.45 | 0.07 to 0.14 | 0.05 to 0.11 | 0.12 to 0.19 |
| `thin-present-64-drop` | 105 | +1.80 | +6.56 | +0.9% | +1.3% | 0.17 | 0.24 | 0.04 to 0.08 | -0.10 to -0.06 | -0.03 to 0.01 |
| `thin-present-64-next` | 105 | +1.93 | +6.75 | +1.0% | +1.8% | 0.19 | 0.35 | 0.04 to 0.08 | -0.07 to -0.04 | 0.07 to 0.11 |
| `thin-present-64-hold` | 105 | +1.83 | +6.82 | +0.9% | +1.2% | 0.16 | 0.23 | 0.04 to 0.08 | -0.10 to -0.06 | -0.04 to -0.00 |
| `thin-present-32-drop` | 64 | +1.27 | +6.44 | +0.7% | +1.1% | 0.13 | 0.21 | 0.03 to 0.05 | -0.10 to -0.08 | -0.03 to -0.01 |
| `thin-present-32-next` | 64 | +1.39 | +6.55 | +0.8% | +1.6% | 0.14 | 0.31 | 0.03 to 0.05 | -0.09 to -0.07 | 0.07 to 0.09 |
| `thin-present-16-drop` | 44 | +0.97 | +6.04 | +0.3% | +1.2% | 0.06 | 0.22 | 0.02 to 0.03 | -0.16 to -0.14 | -0.00 to 0.01 |
| `thin-present-16-next` | 44 | +1.12 | +6.29 | +0.5% | +0.9% | 0.09 | 0.18 | 0.02 to 0.03 | -0.13 to -0.11 | -0.05 to -0.03 |
| `thin-experts-0` | 24 | +0.78 | +5.99 | +0.2% | +0.3% | 0.03 | 0.05 | 0.01 to 0.02 | -0.17 to -0.16 | -0.16 to -0.15 |
| `thin-window-256-present-64-next` | 105 | +1.81 | +6.75 | +0.9% | +1.9% | 0.17 | 0.36 | 0.04 to 0.08 | -0.09 to -0.06 | 0.08 to 0.12 |
| `thin-window-64-present-64-next` | 105 | +1.60 | +6.65 | +0.8% | +1.9% | 0.15 | 0.36 | 0.04 to 0.08 | -0.11 to -0.08 | 0.09 to 0.13 |
| `thin-window-16-present-64-next` | 105 | +1.50 | +6.50 | +0.7% | +2.2% | 0.14 | 0.41 | 0.04 to 0.08 | -0.13 to -0.09 | 0.14 to 0.17 |
| `thin-window-256-experts-0` | 24 | +0.77 | +5.94 | +0.2% | +0.4% | 0.04 | 0.07 | 0.01 to 0.02 | -0.16 to -0.15 | -0.13 to -0.13 |
| `thin-window-64-experts-0` | 24 | +0.74 | +5.93 | +0.2% | +0.7% | 0.04 | 0.14 | 0.01 to 0.02 | -0.16 to -0.15 | -0.07 to -0.06 |
| `thin-window-16-experts-0` | 24 | +0.70 | +5.75 | +0.0% | +0.6% | 0.01 | 0.11 | 0.01 to 0.02 | -0.19 to -0.18 | -0.10 to -0.09 |
| `thin-window-1-experts-0` | 24 | +0.68 | +5.75 | +0.1% | +0.4% | 0.02 | 0.08 | 0.01 to 0.02 | -0.17 to -0.17 | -0.13 to -0.12 |
| `thin-window-64-present-32-next` | 64 | +1.21 | +6.46 | +0.6% | +1.8% | 0.10 | 0.34 | 0.03 to 0.05 | -0.13 to -0.11 | 0.10 to 0.12 |
| `thin-window-64-present-64-drop` | 105 | +1.59 | +6.43 | +0.8% | +1.3% | 0.15 | 0.25 | 0.04 to 0.08 | -0.11 to -0.07 | -0.02 to 0.02 |
| `thin-present-64-next-experts-4` | 105 | +1.75 | +6.62 | +1.0% | +2.0% | 0.19 | 0.37 | 0.04 to 0.08 | -0.08 to -0.04 | 0.10 to 0.14 |
| `thin-present-64-next-experts-2` | 105 | +1.44 | +6.14 | +0.8% | +1.2% | 0.15 | 0.23 | 0.04 to 0.08 | -0.11 to -0.07 | -0.04 to -0.00 |
| `thin-present-32-next-experts-4` | 64 | +1.34 | +6.34 | +0.8% | +1.4% | 0.14 | 0.26 | 0.03 to 0.05 | -0.09 to -0.07 | 0.03 to 0.05 |
| `thin-present-64-next-coarse` | 88 | +1.90 | +6.78 | +1.0% | +1.9% | 0.19 | 0.37 | 0.04 to 0.07 | -0.06 to -0.03 | 0.11 to 0.14 |
| `thin-present-32-next-coarse` | 56 | +1.35 | +6.58 | +0.7% | +1.6% | 0.13 | 0.31 | 0.02 to 0.04 | -0.09 to -0.07 | 0.07 to 0.09 |
| `thin-window-64-present-32-next-experts-4-coarse` | 56 | +1.20 | +6.36 | +0.6% | +1.2% | 0.10 | 0.23 | 0.02 to 0.04 | -0.12 to -0.10 | -0.00 to 0.02 |

The 128, 64, 32 and 16 most used experts take 87%, 59%, 38% and 23% of the routes when sampling, and 81%, 46%, 25% and 13% at temperature 0.

Small differences between forms are noise: at temperature 0 `present-64-drop` keeps fewer guesses than `present-64-next` and has more speed.

The run took nine minutes on the CPU of the M5 Pro Mac mini on 2026-12-25, and the scoring four. `forms.tgz` holds the scores of every form (SHA-256 `b7d6e37662c64fd12947bfd48cd446f7ac027bf4b987571cf4a07aa06ab579c0`) and stays on that Mac. Method: [second_opinion.py](../../second_opinion.py) and [the forms](../../replay/forms-block.json).
