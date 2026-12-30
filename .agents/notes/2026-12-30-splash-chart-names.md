# Name the settings and requests in the Splash charts

## Problem

A newcomer could not read the charts of [Qwen4 beside Splash](../../benchmarks/results/qwen4-beside-splash-v2/report.md) alone. "Sampling of Splash's launch" gave no values, "New code" and "New prose" suggested that the other two prompts ask for old text, and the legend had the version of Splash alone.

## Change

- [versus_charts.py](../../benchmarks/tools/versus_charts.py) names what each short prompt asks for: "Python function", "Go function", "Short story" and "Explanation". It gives the sampling as "temperature 1.0, top-p 0.95, top-k 20".
- The text of the two earlier Splash reports gives the same values. Their images stay as they were.
- Titles of times say that lower is better. The charts of rewriting are called "Rewriting a given text with a small change".
- `versus report --lwie-version` puts the version of LWIE in the legend. The records of a run do not hold it.
- The whole-request charts of rewriting leave out "1,024 tokens". Those replies end where the given text ends, at 431 tokens for prose and about 605 for the code file, in both engines.

## Validation

The old program first rebuilt the published charts and tables without a difference. With the new names every CSV file is byte-identical, and so are the tables of the README. The new images were read by eye. Nothing was measured.
