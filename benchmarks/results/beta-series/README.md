# The end of the beta

What is measured and checked before the beta gets its tag, on one Mac mini with M5 Pro.

- [measure.sh](measure.sh) runs the short fidelity and memory measurements of issues [#240](https://github.com/ddonofrio/lwie/issues/240), [#214](https://github.com/ddonofrio/lwie/issues/214), [#88](https://github.com/ddonofrio/lwie/issues/88), [#159](https://github.com/ddonofrio/lwie/issues/159) and [#239](https://github.com/ddonofrio/lwie/issues/239), one stage after another. [router.py](router.py) has the rule for the time of `router_rounded`.
- [The checklist](checklist.md) asks of every improvement whether it is on in the final binary, or removed with its figure.
- [The runbook](runbook.md) freezes the commit and runs both series, about 8 hours.
- The logs of both installation guides, run from the first to the last command on 2026-12-31: [at the tag `v0.59.25-beta`](guides/run-v0.59.25-beta.txt) and [at `83c6fef5`](guides/run-83c6fef5.txt), just before it. [The program](https://github.com/ddonofrio/lwie/tree/benchmark-raw-data/benchmarks/results/beta-series/guides) that ran them is with the raw data.

`measure.sh`, the runbook and the checklist of the series were lost with a shared folder on 2026-12-29 and written again from the issues and the scripts that they call.

## Rules of measure.sh, fixed before its first run

| Issue | What runs | What it decides |
| --- | --- | --- |
| #240 | Four processes in mirrored order, `best`, `best` again and `router_rounded` after 4,000 and 32,000 tokens | A gain at one length alone counts, for that length. No clear gain, by the rule in [router.py](router.py), ends the issue and the form leaves the code. A gain adds the fidelity runs of [its rule](../qwen4-long-context/README.md#state_joined-after-8000-tokens-and-router_rounded) |
| #214 | Twelve texts after 8,000 tokens with and without `state_joined` | [The same rule](../qwen4-long-context/README.md#state_joined-after-8000-tokens-and-router_rounded). The maintainer decides after an open verdict |
| #191 | The same twelve texts after 4,000, 8,000 and 32,000 tokens, today's forms against `four_lists`, `state_rounded` and both | The same rule, at each length and for each of the three apart. A form goes on for the lengths where it is faster if every arm and route passes the gate and no length shows harm. Both go on together only if the pair passes too. The texts of 32,000 tokens run again with today's forms, because the run of 25 December left a loss of 0.5 points in replies possible. If `router_rounded` gains time, all three forms also run together |
| #88 | Passes of 1 and 8 rows with the arms `none`, `f32` and `all` | [Its rule](../qwen4-verify-pass/README.md#which-stage-starts-it), point 1, and what is left with every stage in registers. The single stages do not run |
| #159 | The process part of the memory plan, and the first steps after 660 s without a command | The plan takes the figure read after the replies. The rest is longer than the 600 s for which the engine keeps its memory resident |
| #239 | One serial Qwen3.5 prompt against the FP16 one at 2,900, 10,000 and 50,000 IDs | [The rule of PREFILL-07](../../../.agents/investigations/prefill-07.md) |
